"""Historical mutual-nearest-neighbor tracking."""

from math import hypot

import numpy as np

from ..dataclasses import MAX_CELL_LABEL, _check_cell_label


def greedy_tracking(
    TLabels, TCenters, lateral_scale, dist_th, z_th, lab_max=0, *, z_scale=1.
):
    lab_max = max(lab_max, 0)
    _check_cell_label(lab_max)
    labmax = int(lab_max)
    y_size, x_size = lateral_scale
    FinalLabels = []
    FinalCenters = []
    label_correspondance = []
    # for each time track to the previous one
    for t, labs in enumerate(TLabels):
        for lab in labs:
            _check_cell_label(lab)
        label_correspondance.append([])
        # if the first time, labels remain the same
        if t == 0:
            FinalLabels.append(TLabels[0])
            FinalCenters.append(TCenters[0])
            for lab in labs:
                labmax = max(labmax, int(lab))
                label_correspondance[0].append([lab, lab])
            continue

        # if not first time, we need to fill the correspondance
        FinalLabels.append([])
        FinalCenters.append([])
        matched = set()
        if len(FinalLabels[t - 1]) and len(labs):
            # Axially excluded pairs cannot win against an eligible finite distance.
            Dists = np.full((len(FinalLabels[t - 1]), len(labs)), np.inf)

            # for each label at t-1
            for i in range(len(FinalLabels[t - 1])):
                z1, x1, y1 = FinalCenters[t - 1][i]
                for j in range(len(TLabels[t])):
                    z2, x2, y2 = TCenters[t][j]
                    if abs(z1 - z2) * z_scale > z_th:
                        continue
                    dx = (x1 - x2) * x_size
                    dy = (y1 - y2) * y_size
                    Dists[i, j] = hypot(dx, dy)

            # for each future cell, which is their closest past one
            a = np.argmin(Dists, axis=0)  # max prob for each future cell to be a past cell

            # for each past cell, which is their closest future one
            b = np.argmin(Dists, axis=1)  # max prob for each past cell to be a future one

            # for each past cell
            for i, j in enumerate(b):
                # j is the index of the closest future cell to cell i
                # check if the closes cell to j cell is i
                if i == a[j]:
                    # check if their distance is below a th
                    if Dists[i, j] < dist_th:
                        # save correspondance and final label
                        matched.add(j)
                        label_correspondance[t].append(
                            [TLabels[t][j], FinalLabels[t - 1][i]]
                        )
                        FinalLabels[t].append(FinalLabels[t - 1][i])
                        FinalCenters[t].append(TCenters[t][j])

        # for each future cell
        for j in range(len(labs)):
            # check if the future cell is in the correspondance
            if j not in matched:
                # if not, save it as a new label
                if labmax == MAX_CELL_LABEL:
                    raise OverflowError("Maximum cell label capacity exceeded.")
                labmax += 1
                label_correspondance[t].append([TLabels[t][j], labmax])
                FinalLabels[t].append(labmax)
                FinalCenters[t].append(TCenters[t][j])
    return FinalLabels, label_correspondance
