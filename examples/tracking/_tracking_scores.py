"""Independent temporal identity scores on explicitly matched detection masks."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def divide(num,den):
    return num/den if den else np.nan


def detection_match(truth, observed):
    mapping = {}
    count_truth = count_obs = 0
    for t,(a,b) in enumerate(zip(truth,observed)):
        ta,t_sizes = np.unique(a[a>0],return_counts=True)
        sb,s_sizes = np.unique(b[b>0],return_counts=True)
        count_truth += len(ta)
        count_obs += len(sb)
        eligible_pixels = (a>0)&(b>0)
        pairs,counts = np.unique(np.column_stack((a[eligible_pixels],b[eligible_pixels])),axis=0,return_counts=True)
        intersection = np.zeros((len(ta),len(sb)),int)
        if len(pairs):
            intersection[np.searchsorted(ta,pairs[:,0]),np.searchsorted(sb,pairs[:,1])] = counts
        union = t_sizes[:,None]+s_sizes[None,:]-intersection
        iou = np.divide(intersection,union,out=np.zeros(union.shape),where=union>0)
        allowed = iou>=.5
        row,col = linear_sum_assignment(iou+allowed*(min(iou.shape)+1),maximize=True)
        mapping.update({(t,int(sb[j])):int(ta[i]) for i,j in zip(row,col) if allowed[i,j]})
    return mapping,count_truth,count_obs


def measure(truth, local, tracked, oracle):
    mapping,n_true,n_observed = oracle
    chains, by_truth = defaultdict(list),defaultdict(list)
    for t,(a,b) in enumerate(zip(local,tracked)):
        assert np.array_equal(a>0,b>0)
        for ident in np.unique(a[a>0]):
            labels = np.unique(b[a==ident])
            assert len(labels)==1
            key = t,int(ident)
            label = int(labels[0])
            linked_truth = mapping.get(key)
            chains[label].append((key,linked_truth))
            if linked_truth is not None:
                by_truth[linked_truth].append((key,label))
    targets = set()
    switches = adjacent_switches = fragment = 0
    for track in by_truth.values():
        fragment += len({lab for _,lab in track})>1
        for (a,l1),(b,l2) in zip(track,track[1:]):
            switches += l1!=l2
            adjacent_switches += l1!=l2 and b[0]-a[0]==1
            targets.add((a,b))
    true = wrong = ambiguous = true_gaps = wrong_gaps = identity_errors = skipped_valid = 0
    for track in chains.values():
        for (a,i),(b,j) in zip(track,track[1:]):
            gap = b[0]-a[0]>1
            if (a,b) in targets:
                true += 1
                true_gaps += gap
            elif i is None or j is None:
                ambiguous += 1
            else:
                wrong += 1
                wrong_gaps += gap
                identity_errors += i!=j
                skipped_valid += i==j
    gaps = sum(b[0]-a[0]>1 for a,b in targets)
    return dict(truth_detections=n_true,input_detections=n_observed,matched_detections=len(mapping),
                detection_precision=divide(len(mapping),n_observed),detection_recall=divide(len(mapping),n_true),
                predicted_tracks=len(chains),truth_link_opportunities=len(targets),
                good_links=true,wrong_links=wrong, wrong_identity_links=identity_errors, skipped_available_links=skipped_valid,
                segmentation_unresolved_links=ambiguous,
                conditional_link_precision=divide(true,true+wrong), strict_link_precision=divide(true,true+wrong+ambiguous),
                link_recall=divide(true,len(targets)),switches=switches,adjacent_switches=adjacent_switches,
                fractured_truth_ids=fragment,opportunity_gaps=gaps,recovered_gaps=true_gaps,wrong_gaps=wrong_gaps)
