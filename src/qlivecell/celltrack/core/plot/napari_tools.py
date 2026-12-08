import numpy as np
from .qt_platform import qt_platform


def napari_tracks(cells):
    napari_tracks_data = []
    for cell in cells:
        for tid, t in enumerate(cell.times):
            center = cell.centers[tid]
            track = [cell.label, t, center[0], center[2], center[1]]
            napari_tracks_data.append(track)

    return np.array(napari_tracks_data)


def get_lineage_graph(mitotic_events):
    graph = {}
    for mito_ev in mitotic_events:
        cell0 = mito_ev[0]
        cell1 = mito_ev[1]
        cell2 = mito_ev[2]
        graph[cell1[0]] = cell0[0]
        graph[cell2[0]] = cell0[0]

    return graph


def get_lineage_root(graph, label):
    # Check if this label is the root of the lineage
    root = False
    lab = label
    # If it's in the keys, this is not the root so look for the root
    while not root:
        if lab in list(graph.keys()):
            lab = graph[lab]
        else:
            root = True
    return lab


def get_mothers(graph, label):
    # Check if this label is the root of the lineage
    root = False
    lab = label
    labels = []

    # If it's in the keys, this is not the root so look for the root
    while not root:
        if lab in list(graph.keys()):
            lab = graph[lab]
            labels.append(lab)
        else:
            root = True
    return labels


def get_lineage(graph, label):
    labels = [label]
    # Check if this label is the root of the lineage
    root = False
    lab = label
    # If it's in the keys, this is not the root so look for the root
    while not root:
        if lab in list(graph.keys()):
            lab = graph[lab]
            labels.append(lab)
        else:
            root = True
    return labels


def get_all_lineages(mitotic_events):
    roots = []


def get_all_daughters(labels, graph, lab):
    vals = np.array(list(graph.values()))
    keys = np.array(list(graph.keys()))

    idxs = np.where(vals == lab)[0]
    last = False
    while not last:
        if len(idxs) == 0:
            last = True
        else:
            for idx in idxs:
                labels.append(keys[idx])
                get_all_daughters(labels, graph, labels[-1])
            last = True
    return labels


def get_daughters(graph, lab):
    vals = np.array(list(graph.values()))
    keys = np.array(list(graph.keys()))
    labels = []
    idxs = np.where(vals == lab)[0]
    last = False
    while not last:
        for idx in idxs:
            labels.append(keys[idx])
        last = True
    return labels


def get_lineage_ends(graph, lineage):
    ends = []
    mothers = np.unique(list(graph.values()))
    for lab in lineage:
        if lab not in mothers:
            ends.append(lab)
    return ends


def get_whole_lineage(mitotic_events, label):
    graph = get_lineage_graph(mitotic_events)
    root = get_lineage_root(graph, label)
    labels = [root]
    lab = root
    labels = get_all_daughters(labels, graph, lab)
    return labels


def arboretum_napari(cellSegTrack_instance):
    import napari
    from napari.utils import Colormap

    cST = cellSegTrack_instance
    controls, colors = cST._plot_args["labels_colors"].get_map()
    custom_cmap = Colormap(colors=colors, controls=controls)

    graph = get_lineage_graph(cST.mitotic_events)

    napari_tracks_data = napari_tracks(cST.jitcells)
    colors = [
        cST._plot_args["labels_colors"].get_control(label)
        for label in napari_tracks_data[:, 0]
    ]
    properties = {"colors": colors}

    with qt_platform():
        viewer = napari.Viewer(ndisplay=3)
    z_size, y_size, x_size = cST.calibration["voxel_size_um"]
    if y_size is not None and x_size is not None and (z_size is not None or cST.slices == 1):
        scale = (1., z_size if cST.slices > 1 else 1., y_size, x_size)
        axis_labels = ("frame", "Z (µm)" if cST.slices > 1 else "plane", "Y (µm)", "X (µm)")
    else:
        scale = (1., 1., 1., 1.)
        axis_labels = ("frame", "plane", "Y (px)", "X (px)")
    for channel in cST._plot_args["channels"]:
        viewer.add_image(
            cST.hyperstack[:, :, channel],
            name=f"Channel {channel}",
            scale=scale,
            rgb=False,
        )

    tracks_layer = viewer.add_tracks(
        napari_tracks_data,
        name="tracks",
        scale=scale,
        properties=properties,
        graph=graph,
        color_by="colors",
        colormaps_dict={"colors": custom_cmap},
    )

    points_layer = viewer.add_points(
        napari_tracks_data[:, 1:],
        scale=scale,
        size=2,
        name="centers",
        properties=properties,
        border_color="colors",
        border_colormap=custom_cmap,
        face_color="colors",
        face_colormap=custom_cmap,
    )

    viewer.dims.axis_labels = axis_labels

    _, widget = viewer.window.add_plugin_dock_widget(
        plugin_name="napari-arboretum", widget_name="Arboretum"
    )
