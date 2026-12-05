import numba as nb
import numpy as np
from numba import njit, prange, uint16
from numba.typed import List

from ..dataclasses import LABEL_DTYPE, _check_cell_label_value
from .ct_tools import _as_label_changes, _check_label_changes, nb_unique, numba_delete
from .input_tools import _check_uint8_args, get_file_names, tif_reader_5D


def compute_batch_times(round, batch_size, batch_overlap, totalsize):
    """
    Compute the start and end indices of a batch given the round number, batch size, batch overlap, and total size.

    Parameters
    ----------
    round : int
        The current round number.
    batch_size : int
        The size of each batch.
    batch_overlap : int
        The overlap between consecutive batches.
    totalsize : int
        The total size of the dataset.

    Returns
    -------
    tuple
        A tuple containing the start and end indices of the batch.

    Notes
    -----
    This function computes the start and end indices of a batch based on the specified parameters. The start index of the batch is calculated as `(batch_size * round) - (batch_overlap * round)`, and the end index is calculated as `min(start_index + batch_size, totalsize)`. This ensures that the end index does not exceed the total size of the dataset.

    Example
    -------
    >>> compute_batch_times(1, 10, 3, 100)
    (1, 10)
    >>> compute_batch_times(2, 10, 3, 100)
    (7, 17)
    >>> compute_batch_times(3, 10, 3, 100)
    (13, 23)
    """
    first = (batch_size * round) - (batch_overlap * round)
    last = first + batch_size
    last = min(last, totalsize)
    return first, last

import re
from string import Formatter

def extract_numbers(files, name_format):
    pattern = ""
    number_fields = 0
    for literal, field, format_spec, conversion in Formatter().parse(name_format):
        pattern += re.escape(literal)
        if field is not None:
            pattern += r"(\d+)"
            number_fields += 1
    if number_fields != 1:
        raise ValueError("name_format must contain one time-point field")
    pattern = re.compile(pattern)

    return [
        int(match.group(1))
        for file in files
        if (match := pattern.fullmatch(file))
    ]

def extract_total_times_from_files(path, name_format=None, extension=".tif", axes=None):
    """
    Extract the total number of time points from files in the specified path.

    Parameters
    ----------
    path : str
        The path to the directory containing the files or directly to a single tif file.
    name_format : str or None
        Filename pattern containing a numeric field, such as {} or t{:04d}.
        If None, retain the existing path-only behavior and count files
        containing the extension.
    extension : str
        Image extension, including the leading dot. Defaults to ".tif".
    axes : str or None
        Axis declaration for an individual decoded TIFF. Defaults to None.

    Returns
    -------
    int
        The total number of time points extracted from the files.

    Notes
    -----
    A single image file is read using `tif_reader_5D` to determine its frame count.
    For a directory, an explicit filename pattern counts matching files regardless
    of their starting number. Path-only calls retain the existing extension count.
    """
    if extension in path:
        stack, metadata = tif_reader_5D(path, axes=axes)
        return stack.shape[0]
    else:
        files = get_file_names(path)
        if name_format is None:
            total_times = 0
            for file in files:
                if extension in file:
                    total_times += 1
        else:
            numbers = extract_numbers(files, name_format+extension)
            total_times = len(numbers)
    return total_times


def check_and_fill_batch_args(batch_args):
    """
    Check and fill missing batch arguments with default values.

    Parameters
    ----------
    batch_args : dict
        Dictionary containing batch arguments.

    Returns
    -------
    dict
        Updated dictionary with batch arguments filled with default values.

    Raises
    ------
    Exception
        If an invalid batch argument is provided or if batch size is smaller than or equal to batch overlap.

    Notes
    -----
    This function checks the provided batch arguments dictionary and fills any missing values with default values.
    Default values for batch arguments are:
        - batch_size: 5
        - batch_overlap: 1
        - name_format: "{}"
        - name_format_save: None
        - extension: ".tif"
        - axes: None (use identified TIFF axes). An explicit declaration
          describes the dimensions of each decoded TIFF.
        - convert_to_8bit: False (keep the original dtype)
        - intensity_range: None (finite increasing bounds required for
          converting non-uint8 data)

    If a batch argument is provided in the input dictionary, it will override the corresponding default value.

    The function ensures that batch size is greater than batch overlap, raising an exception otherwise.

    Example
    -------
    >>> check_and_fill_batch_args({"batch_size": 10, "batch_overlap": 2})
    {'batch_size': 10, 'batch_overlap': 2, 'name_format': '{}', 'extension': '.tif'}

    >>> check_and_fill_batch_args({"batch_size": 3})
    {'batch_size': 3, 'batch_overlap': 1, 'name_format': '{}', 'extension': '.tif'}
    """
    new_batch_args = {
        "batch_size": 5,
        "batch_overlap": 1,
        "name_format": "{}",
        "name_format_save": "{}",
        "extension": ".tif",
        "axes": None,
        "convert_to_8bit": False,
        "intensity_range": None,
    }
    for sarg in batch_args.keys():
        try:
            new_batch_args[sarg] = batch_args[sarg]
        except KeyError:
            raise Exception("key %s is not a correct batch argument" % sarg)

    if "name_format_save" not in batch_args.keys():
        if "name_format" in batch_args.keys():
            new_batch_args["name_format_save"] = batch_args["name_format"]

    new_batch_args["intensity_range"] = _check_uint8_args(
        new_batch_args["convert_to_8bit"], new_batch_args["intensity_range"]
    )
    if new_batch_args["batch_size"] <= new_batch_args["batch_overlap"]:
        raise Exception("batch size has to be bigger than batch overlap")

    return new_batch_args


def init_label_correspondance(unique_labels_T, times, overlap):
    """
    Initialize label correspondences for each time point.

    Parameters
    ----------
    unique_labels_T: List[List[T]]
        Numba types list storing a typed list for each time. Each sublist stores the labels for each time. T is the label type
    times : List[int]
        List of time points.
    overlap : int
        The amount of overlap between consecutive time points.

    Returns
    -------
    List[array(T, 2d, C)]
        Numba typed list storing the label changes for everytime. Each element of the list is a 2D ndarray that stores the label changes for that time. Label_correspondance_T is updated in-place. T is the label type


    Notes
    -----
    This function initializes label correspondences for each time point based on the provided unique labels and time points.

    The `unique_labels_T` parameter should be a list containing unique labels for each time point represented as NumPy arrays.

    The `times` parameter should be a list of time points.

    The `overlap` parameter specifies the amount of overlap between consecutive time points.

    For each time point, label correspondences are initialized as lists of pairs where each pair consists of a label and itself. These correspondences are stored in a list, which is returned at the end.

    If the total number of time points including overlap exceeds the length of `unique_labels_T`, an empty list is returned.

    Example
    -------
    >>> unique_labels_T = [[0,1], [0,1,2], [0,3,4]]
    >>> times = [0, 1]
    >>> overlap = 1
    >>> init_label_correspondance(unique_labels_T, times, overlap)
    [[[1,1], [3, 3], [4, 4]]]
    """
    label_correspondance = []
    t = times[-1] + overlap
    total_t = len(unique_labels_T)

    if t > total_t:
        return label_correspondance

    for _t in range(t, total_t):
        label_pair = [[lab, lab] for lab in unique_labels_T[_t]]
        label_correspondance.append(label_pair)

    return label_correspondance


@njit("ListType(ListType(uint16))(ListType(ListType(uint16)), uint16)")
def nb_list_where(nested_list_2D, val):
    """
    Find indices of a specified value in a nested 2D list.

    Parameters
    ----------
    nested_list_2D : List[List[np.uint16]]
        Nested 2D list to search for the specified value.
    val : np.uint16
        The value to search for in the nested list.

    Returns
    -------
    List[List[np.uint16]]
        Nested list containing indices where the value is found.

    Notes
    -----
    This function is compiled with Numba's JIT (just-in-time) compiler for optimization.

    The `nested_list_2D` parameter should be a nested 2D list containing np.uint16 values.

    The `val` parameter is the value to search for within the nested list.

    This function finds the indices where the specified value is found within the nested list. It returns a nested list containing the indices, where the first sublist contains the indices of the outer lists and the second sublist contains the indices of the inner lists.

    Example
    -------
    >>> nested_list = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    >>> val = np.uint16(5)
    >>> nb_list_where(nested_list, val)
    [[1], [1]]
    """
    result = List([List([np.uint16(0)]) for dim in range(2)])
    for r in result:
        _ = r.pop(0)

    for t in prange(len(nested_list_2D)):
        if val in nested_list_2D[t]:
            i = uint16(nested_list_2D[t].index(val))
            t = uint16(t)
            result[0].append(t)
            result[1].append(i)

    return result


@njit("uint16[:,::1](uint16[:,::1], uint16[:,::1])")
def nb_add_row(arr, r):
    """
    Add a row to a 2D NumPy array.

    Parameters
    ----------
    arr : numpy.ndarray
        2D array to which the row will be added.
    r : numpy.ndarray
        Row to be added to the array.

    Returns
    -------
    numpy.ndarray
        Updated 2D array with the row added.

    Notes
    -----
    This function is compiled with Numba's JIT (just-in-time) compiler for optimization.

    Both `arr` and `r` should be 2D NumPy arrays with dtype np.uint16.

    This function adds the row `r` to the 2D array `arr` along the first axis.

    Example
    -------
    >>> arr = np.array([[1, 2], [3, 4]])
    >>> r = np.array([[5, 6]])
    >>> nb_add_row(arr, r)
    array([[1, 2],
           [3, 4],
           [5, 6]], dtype=uint16)
    """
    arr = np.append(arr, r, axis=0)
    return arr


@njit(parallel=False)
def fill_label_correspondance_T(
    new_label_correspondance_T, unique_labels_T, correspondance
):
    """
    Fill the label correspondences for each time point.

    Parameters
    ----------
    new_label_correspondance_T : List[numpy.ndarray]
        Numba typed list storing the label changes for each time point.
        Each element of the list is a 2D ndarray that stores the label changes for that time.
        Label_correspondance_T is updated in-place.
    unique_labels_T : List[List[T]]
        Numba typed list storing a typed list for each time.
        Each sublist stores the labels for each time.
    correspondance : List[T]
        List containing the correspondences between labels.

    Notes
    -----
    This function fills the label correspondences for each time point based on the provided unique labels and correspondences.

    The `new_label_correspondance_T` parameter should be a Numba typed list storing the label changes for each time point.
    Each element of the list is a 2D ndarray that stores the label changes for that time. Label_correspondance_T is updated in-place.

    The `unique_labels_T` parameter should be a Numba typed list storing a typed list for each time.
    Each sublist stores the labels for each time.

    The `correspondance` parameter is a list containing the correspondences between labels.

    This function iterates over each time point and each label within that time point.
    For each label, it finds the corresponding label index in the correspondences list and constructs a 2D array representing the label change.
    The constructed array is appended to the corresponding 2D array in `new_label_correspondance_T`.

    Example
    -------
    >>> new_label_correspondance_T = [np.array([[0, 1]]), np.array([[1, 2]])]
    >>> unique_labels_T = [[1, 2], [2, 3]]
    >>> correspondance = [1, 2, 3]
    >>> fill_label_correspondance_T(new_label_correspondance_T, unique_labels_T, correspondance)
    >>> new_label_correspondance_T
    [array([[0, 1],
           [1, 2]], dtype=uint16), array([[1, 2]])]
    """

    for postt in prange(len(new_label_correspondance_T)):
        postt = nb.int64(postt)
        for lab in unique_labels_T[postt]:
            pre_lab = correspondance.index(lab)
            _check_cell_label_value(pre_lab)
            _check_cell_label_value(lab)
            arr = np.array([[pre_lab, lab]], dtype=LABEL_DTYPE)
            new_label_correspondance_T[postt] = nb_add_row(
                new_label_correspondance_T[postt], arr
            )


@njit(parallel=False)
def nb_get_max_nest_list(nested2Dlist):
    """
    Get the maximum value from a nested 2D list.

    Parameters
    ----------
    nested2Dlist : List[List[np.number]]
        Nested 2D list of integers.

    Returns
    -------
    np.int64
        The maximum value found in the nested list.

    Notes
    -----
    This function is compiled with Numba's JIT (just-in-time) compiler for optimization.

    The `nested2Dlist` parameter should be a nested 2D list containing np.number values.

    This function iterates over each sublist in the nested list and finds the maximum value.
    It returns the maximum value found in the entire nested list.

    Example
    -------
    >>> nested_list = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    >>> nb_get_max_nest_list(nested_list)
    9
    """
    max_val = -1
    for sublist in nested2Dlist:
        if len(sublist) == 0:
            continue
        max_val = np.maximum(max_val, np.max(sublist))
    return max_val


@njit
def _max_label_outside_batch(unique_labels_T, first, last):
    max_label = -1
    for t, labels in enumerate(unique_labels_T):
        if t < first or t > last:
            for label in labels:
                max_label = max(max_label, label)
    return max_label


@njit(parallel=False)
def update_unique_labels_T(
    post_range_start, post_range_end, label_correspondance_T, unique_labels_T
):
    """
    Update unique labels for each time point based on label correspondences.

    Parameters
    ----------
    post_range_start : int
        The starting index of the range of time points to update.
    post_range_end : int
        The ending index (exclusive) of the range of time points to update.
    label_correspondance_T : List[numpy.ndarray]
        Numba typed list storing the label changes for each time point.
        Each element of the list is a 2D ndarray that stores the label changes for that time.
    unique_labels_T : List[List[T]]
        Numba typed list storing a typed list for each time.
        Each sublist stores the labels for each time.
        T is the label type.

    Notes
    -----
    This function updates the unique labels for each time point based on the provided label correspondences.

    The `post_range_start` parameter specifies the starting index of the range of time points to update.

    The `post_range_end` parameter specifies the ending index (exclusive) of the range of time points to update.

    The `label_correspondance_T` parameter is a Numba typed list storing the label changes for each time point.
    Each element of the list is a 2D ndarray that stores the label changes for that time.

    The `unique_labels_T` parameter is a Numba typed list storing a typed list for each time.
    Each sublist stores the labels for each time. T is the label type.

    Each label is replaced at most once using its original value at that position.
    This preserves encounter order and treats the changes as simultaneous.

    Example
    -------
    >>> label_correspondance_T = [np.array([[1, 2], [3, 4]]), np.array([[5, 6]])]
    >>> unique_labels_T = [[1, 2], [5]]
    >>> update_unique_labels_T(0, 2, label_correspondance_T, unique_labels_T)
    >>> unique_labels_T
    [[2, 4], [6]]
    """
    post_range = prange(post_range_start, post_range_end)
    for postt in post_range:
        _check_label_changes(label_correspondance_T[postt])

    for postt in post_range:
        changes = label_correspondance_T[postt]
        remaining = len(changes)
        if not remaining:
            continue
        labels = unique_labels_T[postt]
        for i, original_label in enumerate(labels):
            for row in range(len(changes)):
                if original_label == changes[row, 0]:
                    labels[i] = changes[row, 1]
                    remaining -= 1
                    break
            if not remaining:
                break


@njit(parallel=False)
def update_new_label_correspondance(
    post_range_start, post_range_end, label_correspondance_T, new_label_correspondance_T
):
    """
    Update new label correspondences based on existing label correspondences.

    Parameters
    ----------
    post_range_start : int
        The starting index of the range of time points to update.
    post_range_end : int
        The ending index (exclusive) of the range of time points to update.
    label_correspondance_T : List[numpy.ndarray]
        Numba typed list storing the label changes for each time point.
        Each element of the list is a 2D ndarray that stores the label changes for that time.
    new_label_correspondance_T : List[numpy.ndarray]
        Numba typed list storing the updated label changes for each time point.
        Each element of the list is a 2D ndarray that stores the updated label changes for that time.

    Notes
    -----
    This function updates new label correspondences based on existing label correspondences.

    The `post_range_start` parameter specifies the starting index of the range of time points to update.

    The `post_range_end` parameter specifies the ending index (exclusive) of the range of time points to update.

    The `label_correspondance_T` parameter is a Numba typed list storing the label changes for each time point.
    Each element of the list is a 2D ndarray that stores the label changes for that time.

    The `new_label_correspondance_T` parameter is a Numba typed list storing the updated label changes for each time point.
    Each element of the list is a 2D ndarray that stores the updated label changes for that time.

    Each compaction row starts with a logical label. Replace it with the
    corresponding pre-edit source when a manual change maps to that label.
    Keep the row order and compacted destinations unchanged.

    Example
    -------
    >>> label_correspondance_T = [np.array([[1, 2], [3, 4]]), np.array([[5, 6]])]
    >>> new_label_correspondance_T = [np.array([[2, 3], [4, 5]]), np.array([[6, 7]])]
    >>> update_new_label_correspondance(0, 2, label_correspondance_T, new_label_correspondance_T)
    >>> new_label_correspondance_T
    [array([[1, 3], [3, 5]]), array([[5, 7]])]
    """
    post_range = prange(post_range_start, post_range_end)
    for postt in post_range:
        _check_label_changes(label_correspondance_T[postt])
        _check_label_changes(new_label_correspondance_T[postt])

    for postt in post_range:
        changes = label_correspondance_T[postt]
        remaining = len(changes)
        if not remaining:
            continue
        rows = new_label_correspondance_T[postt]
        for i in range(len(rows)):
            logical_label = rows[i, 0]
            for row in range(len(changes)):
                if logical_label == changes[row, 1]:
                    rows[i, 0] = changes[row, 0]
                    remaining -= 1
                    break
            if not remaining:
                break


def update_label_correspondance_subs(
    post_range_start,
    post_range_end,
    label_correspondance_T_subs,
    new_label_correspondance_T,
):
    """
    Update label correspondences for a subset of time points based on new label changes.

    Parameters
    ----------
    post_range_start : int
        The starting index of the range of time points to update.
    post_range_end : int
        The ending index (exclusive) of the range of time points to update.
    label_correspondance_T_subs : List[numpy.ndarray]
        List of label correspondences for each time point.
    new_label_correspondance_T : List[numpy.ndarray]
        List of updated label changes for each time point.

    Returns
    -------
    List[numpy.ndarray]
        Updated list of label correspondences.

    Notes
    -----
    This function updates label correspondences for a subset of time points based on new label changes. Does the same as update_new_label_correspondance but without assuming that every label is present.

    The `post_range_start` parameter specifies the starting index of the range of time points to update.

    The `post_range_end` parameter specifies the ending index (exclusive) of the range of time points to update.

    The `label_correspondance_T_subs` parameter is a list of label correspondences for each time point.

    The `new_label_correspondance_T` parameter is a list of updated label changes for each time point.

    For each time point within the specified range, this function iterates over the new label correspondences.
    It updates the label correspondences based on the provided new label changes.

    This function returns the updated list of label correspondences.

    Example
    -------
    >>> label_correspondance_T_subs = [np.array([[1, 2], [3, 4]]), np.array([[5, 6]])]
    >>> new_label_correspondance_T = [np.array([[2, 3], [4, 5]]), np.array([[6, 7]])]
    >>> update_label_correspondance_subs(0, 2, label_correspondance_T_subs, new_label_correspondance_T)
    [array([[1, 3], [3, 5]]), array([[5, 7]])]
    """
    post_range = prange(post_range_start, post_range_end)

    lcts_copy = List(
        [
            label_correspondance_T_subs[_t]
            if _t not in post_range
            else np.empty((0, 2), dtype=LABEL_DTYPE)
            for _t in range(len(label_correspondance_T_subs))
        ]
    )

    for postt in post_range:
        previous_changes = _as_label_changes(label_correspondance_T_subs[postt])
        new_changes = _as_label_changes(new_label_correspondance_T[postt])
        for lcid in range(len(new_changes)):
            lab_change = new_changes[lcid : lcid + 1]
            pre_label = lab_change[0][0]
            post_label = lab_change[0][1]

            if pre_label not in previous_changes[:, 1]:
                if not any((lcts_copy[postt][:] == lab_change[0]).all(1)):
                    # check if lab_change already in there
                    lcts_copy[postt] = nb_add_row(lcts_copy[postt], lab_change)

            # Second case is pre label is there.
            else:
                # Where is pre label in the post labels
                idx = np.where(previous_changes[:, 1] == pre_label)
                original_pre_label = previous_changes[idx[0][0], 0]
                new_lab_change = np.array(
                    [[original_pre_label, post_label]], dtype=LABEL_DTYPE
                )
                lcts_copy[postt] = nb_add_row(lcts_copy[postt], new_lab_change)

        for lcid in range(len(previous_changes)):
            lab_change = previous_changes[lcid : lcid + 1]
            pre_label = lab_change[0][0]

            if pre_label not in lcts_copy[postt][:, 0]:
                lcts_copy[postt] = nb_add_row(lcts_copy[postt], lab_change)

    return lcts_copy


# Check if the pre_label of a new label change is in the subs label change post
# If it is there the substitution will be done later, if it is not there, it
# will be added.
@njit(parallel=False)
def fill_label_correspondance_T_subs(
    label_correspondance_T_subs, new_label_correspondance_T
):
    """
    Fill label correspondences for a subset of time points with new label changes.

    Parameters
    ----------
    label_correspondance_T_subs : List[numpy.ndarray]
        List of label correspondences for a subset of time points.
    new_label_correspondance_T : List[numpy.ndarray]
        List of new label changes for each time point.

    Notes
    -----
    This function fills label correspondences for a subset of time points with new label changes.

    The `label_correspondance_T_subs` parameter is a list of label correspondences for a subset of time points.

    The `new_label_correspondance_T` parameter is a list of new label changes for each time point.

    For each time point in the subset, this function iterates over the new label changes.
    If the pre-label of a new label change is not already in the label correspondences, it adds the new label change.

    This function modifies the label_correspondance_T_subs list in place.

    Example
    -------
    >>> label_correspondance_T_subs = [np.array([[1, 2], [3, 4]]), np.array([[5, 6]])]
    >>> new_label_correspondance_T = [np.array([[2, 3], [5, 6]]), np.array([[6, 7]])]
    >>> fill_label_correspondance_T_subs(label_correspondance_T_subs, new_label_correspondance_T)
    >>> label_correspondance_T_subs
    [array([[1, 2], [3, 4], [5, 6]]), array([[5, 6]])]
    """
    for postt in range(len(label_correspondance_T_subs)):
        _check_label_changes(label_correspondance_T_subs[postt])
        _check_label_changes(new_label_correspondance_T[postt])

    for _postt in prange(len(label_correspondance_T_subs)):
        postt = np.int64(_postt)
        lab_corr_range = range(len(new_label_correspondance_T[postt]))
        for lcid in lab_corr_range:
            lab_change = new_label_correspondance_T[postt][lcid]
            pre_label = lab_change[0]
            post_label = lab_change[1]
            lab_change = np.array([[pre_label, post_label]], dtype=LABEL_DTYPE)
            if pre_label not in label_correspondance_T_subs[postt][:, 1]:
                label_correspondance_T_subs[postt] = nb_add_row(
                    label_correspondance_T_subs[postt], lab_change
                )


@njit(parallel=False)
def remove_static_labels_label_correspondance(
    post_range_start, post_range_end, label_correspondance_T
):
    """
    Remove static labels from label correspondences for a range of time points.

    Parameters
    ----------
    post_range_start : int
        The starting index of the range of time points to process.
    post_range_end : int
        The ending index (exclusive) of the range of time points to process.
    label_correspondance_T : List[numpy.ndarray]
        List of label correspondences for each time point.

    Returns
    -------
    List[numpy.ndarray]
        Updated list of label correspondences.

    Notes
    -----
    This function removes static labels from label correspondences for a range of time points.

    The `post_range_start` parameter specifies the starting index of the range of time points to process.

    The `post_range_end` parameter specifies the ending index (exclusive) of the range of time points to process.

    The `label_correspondance_T` parameter is a list of label correspondences for each time point.

    For each time point within the specified range, this function iterates over the label correspondences.
    If a label change has the same pre-label and post-label, it is considered static and removed from the list.

    This function modifies the label_correspondance_T list in place.

    Example
    -------
    >>> label_correspondance_T = [np.array([[1, 2], [3, 3], [4, 5]]), np.array([[2, 2], [3, 4]])]
    >>> remove_static_labels_label_correspondance(0, 2, label_correspondance_T)
    >>> label_correspondance_T
    [array([[1, 2], [4, 5]]), array([[3, 4]])]
    """
    post_range = prange(post_range_start, post_range_end)
    for postt in post_range:
        lc_remove = List()
        for lc in range(len(label_correspondance_T[postt])):
            lab_change = label_correspondance_T[postt][lc]
            if lab_change[0] == lab_change[1]:
                lc_remove.append(lc)

        lc_remove.reverse()
        for lc in lc_remove:
            label_correspondance_T[postt] = numba_delete(
                label_correspondance_T[postt], lc
            )
    return label_correspondance_T


def _future_label_changes(
    first_future_time, label, label_correspondance_T, unique_labels_T, end_time=None
):
    label = LABEL_DTYPE(label)
    if end_time is None:
        end_time = len(unique_labels_T)
    for t in range(first_future_time, end_time):
        table = label_correspondance_T[t]
        if label in table[:, 1]:
            yield t, np.where(table[:, 1] == label)[0][0]
        elif label in unique_labels_T[t] and label not in table[:, 0]:
            yield t, None


def add_lab_change(
    first_future_time, lab_change, label_correspondance_T, unique_labels_T
):
    """Add label change to list of label correspondances

    There are two scenarios:
        - pre_label is in the post_label position of a previously added lab_change in such case, the post_label is updated with the new one.
        - pre label is not on any post_label position. In this case lab_change is added directly.

    Parameters
    ----------
    first_future_time : int
        First future time from which the lab_change applies. Usually this is the first time of the next batch.
    lab_change : numpy.ndarray
        A label change is a 2D numpy array with the shape [[pre_label, post_label]]. The dtype of the array is the same as the types of the labels
    label_correspondance_T: List[array(T, 2d, C)]
        Numba typed list storing the label changes for everytime. Each element of the list is a 2D ndarray that stores the label changes for that time. Label_correspondance_T is updated in-place. T is the label type
    unique_labels_T: List[List[T]]
        Numba types list storing a typed list for each time. Each sublist stores the labels for each time. T is the label type

    Example 1: 1st scenario
    -------
    >>> first_future_time = 1
    >>> lab_change = np.array([[2, 4]])
    >>> label_correspondance_T = [np.array([[0,1], [1,2]]) , np.array([[0,1], [1,2]]), np.array([[0,1], [1,2]])]
    >>> unique_labels_T = [[0,1], [0,1], [0,1]]
    >>> add_lab_change(first_future_time, lab_change, label_correspondance_T, unique_labels_T)
    >>> label_correspondance_T
    [[[0,1], [1,2]] , [[0,1], [1,4]], [[0,1], [1,4]]]

    Example 2: 2nd scenario
    -------
    >>> first_future_time = 2
    >>> lab_change = np.array([[0, 1]])
    >>> label_correspondance_T = [np.array([[1,2]]) , np.array([[1,2]]), np.array([[1,2]])]
    >>> unique_labels_T = [[0,1], [0,1], [0,1]]
    >>> add_lab_change(first_future_time, lab_change, label_correspondance_T, unique_labels_T)
    >>> label_correspondance_T
    [[[1,2]] , [[1,2]], [[1,2], [0,1]]]
    """

    lab_change = _as_label_changes(lab_change)

    for t, row in _future_label_changes(
        first_future_time, lab_change[0][0], label_correspondance_T, unique_labels_T
    ):
        if row is not None:
            label_correspondance_T[t][row, 1] = lab_change[0][1]
            if (
                label_correspondance_T[t][row, 0]
                == label_correspondance_T[t][row, 1]
            ):
                label_correspondance_T[t] = numba_delete(
                    label_correspondance_T[t], row
                )
        else:
            label_correspondance_T[t] = nb_add_row(
                label_correspondance_T[t], lab_change
            )


@njit()
def get_unique_lab_changes(label_correspondance_T):
    """
    Get unique label changes from a list of 2D arrays.

    Parameters
    ----------
    label_correspondance_T : List[numpy.ndarray]
        List of 2D arrays containing label correspondences.

    Returns
    -------
    numpy.ndarray
        Unique label changes represented as a 2D array.

    Notes
    -----
    This function is compiled with Numba's JIT (just-in-time) compiler for optimization.

    Example
    -------

    >>> label_correspondance_T = [[[0,1], [1,2]] , [[0,1], [1,2]], [[0,1], [1,2]]]
    >>> get_unique_lab_changes(label_correspondance_T)
    [[[0,1], [1,2]]]
    """
    lc_flatten = np.empty((0, 2), dtype="uint16")
    for t in prange(len(label_correspondance_T)):
        for lcid in range(len(label_correspondance_T[t])):
            lc_flatten = nb_add_row(
                lc_flatten, label_correspondance_T[t][lcid : lcid + 1]
            )

    return nb_unique(lc_flatten, axis=0)


@njit()
def update_apo_cells(apoptotic_events, t, lab_change):
    """
    Update apoptotic events based on label changes.

    Parameters
    ----------
    apoptotic_events : List[List[int]]
        List of apoptotic events represented as lists of integers. An apoptotic event has the shape [label, time]
    t : numpy.int64
        Time index for the update.
    lab_change : numpy.ndarray
        A label change represented as a 2D numpy array with the shape [[pre_label, post_label]].
        The dtype of the array should be the same as the types of the labels.

    Notes
    -----
    This function is compiled with Numba's JIT (just-in-time) compiler for optimization.

    This function updates the apoptotic events list based on the provided label change. If the time of an apoptotic event is greater than or equal to `t` and its label matches the previous label in `lab_change`, the label is updated to the new label.

    Example
    -------
    >>> apoptotic_events = [[1, 5], [2, 7], [3, 9]]
    >>> t = np.int64(6)
    >>> lab_change = np.array([[2, 4]])
    >>> update_apo_cells(apoptotic_events, t, lab_change)
    >>> apoptotic_events
    [[1, 5], [4, 7], [3, 9]]
    """
    for apo_ev in apoptotic_events:
        if apo_ev[1] >= t:
            if apo_ev[0] == lab_change[0][0]:
                apo_ev[0] = lab_change[0][1]


@njit()
def update_mito_cells(mitotic_events, t, lab_change):
    """
    Update mitotic cells based on label changes.

    Parameters
    ----------
    mitotic_events : List[List[List[int64]]]
        List of mitotic events, where each event has the form [[mother], [daughter1], [daughter2]]. And each cell has the form [label, time]
    t : int
        The current time.
    lab_change : numpy.ndarray
        A label change representing pre-label and post-label.

    Notes
    -----
    This function updates mitotic cells based on label changes at the current time.

    The `mitotic_events` parameter is a nested list representing mitotic events.
    Each event contains a list of mitotic cells, where each cell is represented as [pre_label, post_label].

    The `t` parameter specifies the current time.

    The `lab_change` parameter is a 2D numpy array representing a label change with shape [[pre_label, post_label]].

    For each mitotic event and mitotic cell, if the cell's time is greater than or equal to the current time `t`
    and its pre-label matches the pre-label in the `lab_change`, the cell's label is updated to the post-label.

    Example
    -------
    >>> mitotic_events = [[[0, 0], [1, 1], [2,1]]]
    >>> lab_change = np.array([[1, 6]])
    >>> update_mito_cells(mitotic_events, 1, lab_change)
    >>> mitotic_events
     [[[0, 0], [6, 1], [2,1]]]
    """
    for mito_ev in mitotic_events:
        for mito_cell in mito_ev:
            if mito_cell[1] >= t:
                if mito_cell[0] == lab_change[0][0]:
                    mito_cell[0] = lab_change[0][1]


@njit()
def update_blocked_cells(blocked_cells, lab_change):
    """
    Update blocked cells with a new label.

    Parameters
    ----------
    blocked_cells : List[int]
        List of blocked cells represented by their labels.
    lab_change : numpy.ndarray
        A label change representing pre-label and post-label.

    Notes
    -----
    This function updates blocked cells with a new label.

    The `blocked_cells` parameter is a list of blocked cells represented by their labels.

    The `lab_change` parameter is a 2D numpy array representing a label change with shape [[pre_label, post_label]].

    For each blocked cell in the list, if its label matches the pre-label in the `lab_change`, it updates the label to the post-label.

    Example
    -------
    >>> blocked_cells = [1, 2, 3, 4]
    >>> lab_change = np.array([[3, 6]])
    >>> update_blocked_cells(blocked_cells, lab_change)
    >>> blocked_cells
    [1, 2, 6, 4]
    """
    for blid, blabel in enumerate(blocked_cells):
        if blabel == lab_change[0][0]:
            blocked_cells[blid] = lab_change[0][1]


@njit(parallel=False)
def get_mito_cells_to_remove(lab, t, mitotic_events):
    """
    Get mitotic events to remove associated with a specific cell label at a given time.

    Parameters
    ----------
    lab : int
        The label of the cell to check for mitotic events.
    t : int
        The current time.
    mitotic_events : List[List[List[int]]]
        List of mitotic events, where each event contains three cells: mother and two daughters.
        Each cell is represented as [label, time].

    Returns
    -------
    List[int]
        List of indices of mitotic events to remove.

    Notes
    -----
    This function retrieves mitotic events associated with a specific cell label at a given time.

    The `lab` parameter specifies the label of the cell to check for mitotic events.

    The `t` parameter specifies the current time.

    The `mitotic_events` parameter is a nested list representing mitotic events.
    Each event contains three cells: mother and two daughters.
    Each cell is represented as [label, time].

    The function iterates over the mitotic events and identifies those associated with the specified cell label and time.

    Example
    -------
    >>> mitotic_events = [[[1, 1], [2, 1], [3, 1]], [[4, 2], [5, 2], [6, 2]], [[7, 3], [8, 3], [9, 3]]]
    >>> get_mito_cells_to_remove(5, 2, mitotic_events)
    [1]
    """
    mcell = List([lab, t])
    mevs_remove = List([0])
    for ev in prange(len(mitotic_events)):
        mitoev = mitotic_events[ev]
        if mcell in mitoev:
            mevs_remove.append(ev)
    return mevs_remove[1:]


@njit()
def check_and_remove_if_cell_mitotic(lab, t, mitotic_events):
    """
    Check and remove mitotic events associated with a specific cell label at a given time.

    Parameters
    ----------
    lab : int
        The label of the cell to check for mitotic events.
    t : int
        The current time.
    mitotic_events : List[List[List[int]]]
        List of mitotic events, where each event contains three cells: mother and two daughters.
        Each cell is represented as [label, time].

    Notes
    -----
    This function checks for and removes mitotic events associated with a specific cell label at a given time.

    The `lab` parameter specifies the label of the cell to check for mitotic events.

    The `t` parameter specifies the current time.

    The `mitotic_events` parameter is a nested list representing mitotic events.
    Each event contains three cells: mother and two daughters.
    Each cell is represented as [label, time].

    The function iterates over the mitotic events and removes those associated with the specified cell label and time.

    Example
    -------
    >>> mitotic_events = [[[1, 1], [2, 1], [3, 1]], [[4, 2], [5, 2], [6, 2]], [[7, 3], [8, 3], [9, 3]]]
    >>> check_and_remove_if_cell_mitotic(5, 2, mitotic_events)
    >>> mitotic_events
    [[[1, 1], [2, 1], [3, 1]], [[7, 3], [8, 3], [9, 3]]]
    """
    mevs_remove = get_mito_cells_to_remove(lab, t, mitotic_events)
    for i in prange(len(mevs_remove) - 1, -1, -1):
        ev = mevs_remove[i]
        _ = mitotic_events.pop(ev)
    return


@njit(parallel=False)
def get_apo_cells_to_remove(lab, t, apoptotic_events):
    """
    Get apoptotic events to remove associated with a specific cell label at a given time.

    Parameters
    ----------
    lab : int
        The label of the cell to check for apoptotic events.
    t : int
        The current time.
    apoptotic_events : List[List[int]]
        List of apoptotic events, where each event contains a list of apoptotic cells.
        Each cell is represented as [label, time].

    Returns
    -------
    List[int]
        List of indices of apoptotic events to remove.

    Notes
    -----
    This function retrieves apoptotic events associated with a specific cell label at a given time.

    The `lab` parameter specifies the label of the cell to check for apoptotic events.

    The `t` parameter specifies the current time.

    The `apoptotic_events` parameter is a nested list representing apoptotic events.
    Each event contains a list of apoptotic cells, where each cell is represented as [label, time].

    The function iterates over the apoptotic events and identifies those associated with the specified cell label and time.

    Example
    -------
    >>> apoptotic_events = [[2, 1], [4, 2], [6, 3]]
    >>> get_apo_cells_to_remove(4, 2, apoptotic_events)
    [1]
    """
    acell = List([lab, t])
    aevs_remove = List([0])
    for ev in prange(len(apoptotic_events)):
        apoev = apoptotic_events[ev]
        if acell == apoev:
            aevs_remove.append(ev)
    return aevs_remove[1:]


@njit()
def check_and_remove_if_cell_apoptotic(lab, t, apoptotic_events):
    """
    Check and remove apoptotic events associated with a specific cell label at a given time.

    Parameters
    ----------
    lab : int
        The label of the cell to check for apoptotic events.
    t : int
        The current time.
    apoptotic_events : List[List[int]]
        List of apoptotic events, where each event contains a list of apoptotic cells.
        Each cell is represented as [label, time].

    Notes
    -----
    This function checks for and removes apoptotic events associated with a specific cell label at a given time.

    The `lab` parameter specifies the label of the cell to check for apoptotic events.

    The `t` parameter specifies the current time.

    The `apoptotic_events` parameter is a nested list representing apoptotic events.
    Each event contains a list of apoptotic cells, where each cell is represented as [label, time].

    The function iterates over the apoptotic events and removes those associated with the specified cell label and time.

    Example
    -------
    >>> apoptotic_events = [[2, 1], [4, 2], [6, 3]]
    >>> check_and_remove_if_cell_apoptotic(4, 2, apoptotic_events)
    >>> apoptotic_events
    [[2, 1], [6, 3]]
    """
    aevs_remove = get_apo_cells_to_remove(lab, t, apoptotic_events)
    for i in prange(len(aevs_remove) - 1, -1, -1):
        ev = aevs_remove[i]
        _ = apoptotic_events.pop(ev)
    return


@njit(parallel=False)
def extract_unique_labels_T(labels, start, times):
    """
    Extract unique labels at each time point within a specified range.

    Parameters
    ----------
    labels : numpy.ndarray
        Numpy array containin the segmented masks as a label array
    start : int
        The starting index of the time range.
    times : int
        The total number of time points.

    Returns
    -------
        unique_labels_T: List[List[T]]

    Tuple[List[List[int]], List[int]]
        A tuple containing two lists:
        - Numba types list storing a typed list for each time. Each sublist stores the labels for each time. T is the label type
        - List of corresponding time point indices. Necessary for parallel computation

    Notes
    -----
    This function extracts unique labels at each time point within a specified range.

    The `labels` parameter is a numpy array containin the segmented masks as a label array. Usually of shape (T, Z, Y, X)

    The `start` parameter specifies the starting index of the time range.

    The `times` parameter specifies the total number of time points.

    The function iterates over the specified time range and calculates unique labels for each time point. 0 is considered background.

    Example
    -------
    >>> labels = np.array([[[
       [1, 1, 0, 0],
       [1, 1, 0, 0],
       [0, 0, 2, 2],
       [0, 0, 2, 2]
       ]]])
    >>> extract_unique_labels_T(labels, 0, 1)
    ([[1, 2]], [0, 1])
    """
    labs_t = List()
    order = List()
    for t in prange(times - start):
        ids = t + start
        stack = labels[ids]
        new_labs_t = np.unique(stack)
        if new_labs_t.size and new_labs_t[0] == 0:
            new_labs_t = new_labs_t[1:]
        new_labs_t = new_labs_t - LABEL_DTYPE(1)
        new_labs_t = List(new_labs_t)
        labs_t.append(new_labs_t)
        order.append(np.int64(t))
    return labs_t, order


@njit
def combine_lists(list1, list2):
    """
    Combine two lists into one.

    Parameters
    ----------
    list1 : List[T]
        The first list to combine.
    list2 : List[T]
        The second list to combine.

    Notes
    -----
    This function combines two lists into one.

    The `list1` parameter is the first list to combine.

    The `list2` parameter is the second list to combine.

    Example
    -------
    >>> list1 = [1, 2, 3]
    >>> list2 = [4, 5, 6]
    >>> combine_lists(list1, list2)
    >>> list1
    [1, 2, 3, 4, 5, 6]
    """
    for l in list2:
        list1.append(l)


@njit
def reorder_list(lst, order):
    """
    Reorder a list based on a specified order.

    Parameters
    ----------
    lst : List[T]
        The list to reorder.
    order : List[int]
        The order specifying how to reorder the list.

    Returns
    -------
    List[T]
        The reordered list.

    Notes
    -----
    This function reorders a list based on a specified order.

    The `lst` parameter is the list to reorder.

    The `order` parameter specifies how to reorder the list. It contains indices indicating the new order of elements.

    Example
    -------
    >>> lst = [10, 20, 30, 40, 50]
    >>> order = [2, 0, 4, 1, 3]
    >>> reorder_list(lst, order)
    [30, 10, 50, 20, 40]
    """
    new_list = List()
    for o in order:
        new_list.append(lst[o])

    return new_list


@njit
def get_mito_info(mitotic_events):
    """
    Extract information about mitotic events.

    Parameters
    ----------
    mitotic_events : List[List[List[int]]]
        List of mitotic events, where each event contains three cells: mother and two daughters.
        Each cell is represented as [label, time].

    Returns
    -------
    Tuple[List[int], List[int], List[int], List[int]]
        A tuple containing four lists:
        - List of labels of mother cells.
        - List of times of mother cells.
        - List of labels of daughter cells.
        - List of times of daughter cells.

    Notes
    -----
    This function extracts information about mitotic events, including the labels and times of mother and daughter cells.

    The `mitotic_events` parameter is a list of mitotic events, where each event contains three cells: mother and two daughters.
    Each cell is represented as [label, time].

    Example
    -------
    >>> mitotic_events = [[[1, 1], [2, 1], [3, 1]], [[4, 2], [5, 2], [6, 2]], [[7, 3], [8, 3], [9, 3]]]
    >>> get_mito_info(mitotic_events)
    ([1, 4, 7], [1, 2, 3], [2, 5, 8], [1, 2, 3])
    """
    mito_mothers_ts = []
    mito_mothers_labs = []
    mito_daughters_ts = []
    mito_daughters_labs = []
    for mito_ev in mitotic_events:
        mito_mothers_labs.append(mito_ev[0][0])
        mito_mothers_ts.append(mito_ev[0][1])
        mito_daughters_labs.append(mito_ev[1][0])
        mito_daughters_ts.append(mito_ev[1][1])
        mito_daughters_labs.append(mito_ev[2][0])
        mito_daughters_ts.append(mito_ev[2][1])

    return mito_mothers_labs, mito_mothers_ts, mito_daughters_labs, mito_daughters_ts


@njit
def get_apo_info(apoptotic_event):
    """
    Extract information about apoptotic events.

    Parameters
    ----------
    apoptotic_event : List[List[int]]
        List of apoptotic cells, where each cell contains the label and time.
        Each cell is represented as [label, time].

    Returns
    -------
    Tuple[List[int], List[int]]
        A tuple containing two lists:
        - List of labels of apoptotic cells.
        - List of times of apoptotic cells.

    Notes
    -----
    This function extracts information about apoptotic events, including the labels and times of apoptotic cells.

    The `apoptotic_event` parameter is a list of apoptotic cells, where each cell contains the label and time.
    Each cell is represented as [label, time].

    Example
    -------
    >>> apoptotic_event = [[1, 1], [2, 2], [3, 3]]
    >>> get_apo_info(apoptotic_event)
    ([1, 2, 3], [1, 2, 3])
    """
    apo_ts = []
    apo_labs = []
    for apo_cell in apoptotic_event:
        apo_labs.append(apo_cell[0])
        apo_ts.append(apo_cell[1])

    return apo_labs, apo_ts


def _init_hints():
    """
    Initialize hints for label inference.

    Returns
    -------
    List[List[array(uint16, 1d, C)]]
        An empty list initialized to store hints for label inference.

    Notes
    -----
    This function initializes an empty list to store hints for label inference.

    Example
    -------
    >>> _init_hints()
    []
    """
    hints = List([List([np.array([0], dtype="uint16")])])
    del hints[:]
    return hints


@njit(parallel=False)
def get_hints(hints, mitotic_events, apoptotic_events, unique_labels_T):
    """
    Get hints for label inference based on mitotic and apoptotic events.

    Parameters
    ----------
    hints : List[List[array(uint16, 1d, C)]]
        List of lists storing hints for label inference for each time.
    mitotic_events : List[List[List[int]]]
        List of mitotic events, where each event contains three cells: mother and two daughters.
        Each cell is represented as [label, time].
    apoptotic_events : List[List[int]]
        List of apoptotic cells, where each cell contains the label and time.
        Each cell is represented as [label, time].
    unique_labels_T : List[List[uint16]]
        List of lists storing unique labels for each time point.

    Notes
    -----
    This function generates hints for label inference based on mitotic, apoptotic events and cell appearance and disappearance.

    The `hints` parameter is a list of lists storing hints for label inference.

    The `mitotic_events` parameter is a list of mitotic events, where each event contains three cells: mother and two daughters.
    Each cell is represented as [label, time].

    The `apoptotic_events` parameter is a list of apoptotic cells, where each cell contains the label and time.
    Each cell is represented as [label, time].

    The `unique_labels_T` parameter is a list of lists storing unique labels for each time point.

    Example
    -------
    >>> hints = [[np.array([0], dtype='uint16')]]
    >>> mitotic_events = [[[1, 1], [2, 1], [3, 1]], [[4, 2], [5, 2], [6, 2]]]
    >>> apoptotic_events = [[2, 3], [5, 4]]
    >>> unique_labels_T = [[1, 2, 3], [2, 3, 4]]
    >>> get_hints(hints, mitotic_events, apoptotic_events, unique_labels_T)
    """
    # get hints of conflicts in current batch
    del hints[:]

    (
        mito_mothers_labs,
        mito_mothers_ts,
        mito_daughters_labs,
        mito_daughters_ts,
    ) = get_mito_info(mitotic_events)
    apo_labs, apo_ts = get_apo_info(apoptotic_events)

    new_list = List([np.array([0], dtype="uint16")])
    del new_list[:]
    hints.append(new_list)
    hints[0].append(np.empty((0,), dtype="uint16"))

    for tg in prange(len(unique_labels_T) - 1):
        new_list = List([np.array([0], dtype="uint16")])
        del new_list[:]
        hints.append(new_list)

        # Get cells that disappear
        disappeared = setdiff1d_nb(unique_labels_T[tg], unique_labels_T[tg + 1])

        # Get labels of mother cells in current time
        labs_mito = [
            mito_mothers_labs[i] for i, t in enumerate(mito_mothers_ts) if t == tg
        ]

        # Get labels of apoptotic cells in current time
        labs_apo = [apo_labs[i] for i, t in enumerate(apo_ts) if t == tg]

        # Merge both lists
        labs = np.asarray(labs_mito + labs_apo)

        # Create a boolean mask for elements of disappeared that are in labs
        mask = in1d_nb(disappeared, labs)

        # Get indices of True values in the mask
        indices = np.where(mask)[0]

        # Delete disappeared cells that are marked as mothers
        disappeared = np.delete(disappeared, indices)

        hints[tg].append(disappeared.astype("uint16"))

        # Get cells that appeared
        appeared = setdiff1d_nb(unique_labels_T[tg + 1], unique_labels_T[tg])

        # Get labels of daughter cells in current time
        labs = np.asarray(
            [
                mito_daughters_labs[i]
                for i, t in enumerate(mito_daughters_ts)
                if t == tg + 1
            ]
        )

        # Create a boolean mask for elements of appeared that are in labs
        mask = in1d_nb(appeared, labs)

        # Get indices of True values in the mask
        indices = np.where(mask)[0]

        # Delete disappeared cells that are marked as mothers
        appeared = np.delete(appeared, indices)

        hints[tg + 1].append(appeared.astype("uint16"))
    hints[-1].append(np.empty((0,), dtype="uint16"))
    return


@nb.njit("uint16[:](ListType(uint16), ListType(uint16))")
def setdiff1d_nb(arr1, arr2):
    """
    Compute the set difference between two 1D arrays of unsigned 16-bit integers.

    Parameters
    ----------
    arr1 : ListType(uint16)
        First array.
    arr2 : ListType(uint16)
        Second array.

    Returns
    -------
    uint16[:]
        Resulting array containing elements from `arr1` not present in `arr2`.

    Notes
    -----
    This function computes the set difference between two 1D arrays of unsigned 16-bit integers.
    It returns an array containing elements from `arr1` that are not present in `arr2`.

    Example
    -------
    >>> arr1 = [1, 2, 3, 4, 5]
    >>> arr2 = [3, 4, 5, 6, 7]
    >>> setdiff1d_nb(arr1, arr2)
    array([1, 2], dtype=uint16)
    """
    delta = set(arr2)

    # : build the result
    result = np.empty(len(arr1), dtype=np.uint16)
    j = 0
    for i in prange(len(arr1)):
        if arr1[i] not in delta:
            result[j] = arr1[i]
            j += 1
    return result[:j]


@njit(parallel=False)
def in1d_nb(matrix, index_to_remove):
    """
    Check if elements of a matrix are present in a set of indices to remove.

    Parameters
    ----------
    matrix : numpy.ndarray
        Input matrix.
    index_to_remove : ListType(int)
        List of indices to be checked for presence.

    Returns
    -------
    numpy.ndarray
        Boolean array indicating whether each element of the matrix is present in the set of indices to remove.

    Notes
    -----
    This function checks if elements of a matrix are present in a set of indices to remove.
    It returns a boolean array indicating whether each element of the matrix is present in the set of indices to remove.

    Example
    -------
    >>> matrix = np.array([1, 2, 3, 4, 5])
    >>> index_to_remove = [3, 4]
    >>> in1d_nb(matrix, index_to_remove)
    array([False, False, False, True, True])
    """
    out = np.empty(matrix.shape[0], dtype=nb.boolean)
    index_to_remove_set = set(index_to_remove)

    for i in nb.prange(matrix.shape[0]):
        if matrix[i] in index_to_remove_set:
            out[i] = True
        else:
            out[i] = False

    return out


def _update_mito_apo_events(
    apoptotic_events, mitotic_events, new_label_correspondance_T
):
    """
    Update labels in apoptotic and mitotic events based on a new label correspondence.

    Parameters
    ----------
    apoptotic_events : List
        List of apoptotic events, where each event is represented as [label, time].
    mitotic_events : List
        List of mitotic events, where each event is a list of cells [mother, daughter1, daughter2].
    new_label_correspondance_T : List
        New label correspondence for each time point.

    Returns
    -------
    None
        The function modifies the input apoptotic and mitotic events in place.
    """
    for apo_ev in apoptotic_events:
        if apo_ev[0] in new_label_correspondance_T[apo_ev[1]][:, 0]:
            idx = np.where(new_label_correspondance_T[apo_ev[1]][:, 0] == apo_ev[0])
            new_lab = new_label_correspondance_T[apo_ev[1]][idx[0][0], 1]
            apo_ev[0] = new_lab

    for mito_ev in mitotic_events:
        for mito_cell in mito_ev:
            if mito_cell[0] in new_label_correspondance_T[mito_cell[1]][:, 0]:
                idx = np.where(
                    new_label_correspondance_T[mito_cell[1]][:, 0] == mito_cell[0]
                )
                new_lab = new_label_correspondance_T[mito_cell[1]][idx[0][0], 1]
                mito_cell[0] = new_lab
