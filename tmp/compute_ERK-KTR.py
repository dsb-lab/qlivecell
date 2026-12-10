from src.cytodonut.cytodonut import *

from celltrack import get_file_name, read_img_with_resolution, load_cells

from embryosegmentation import load_ES

if __name__ == '__main__':
    path_data='path/to/registered_images/'
    path_save='path/to/tracking_results/'
    file = get_file_name(path_data, "movie")

    IMGS, xyres, zres = read_img_with_resolution(path_data+file, channel=1)

    cells, CT_info = load_cells(path_save, embcode)
    
    EmbSeg = load_ES(path_save, embcode)
    
    erkktr = ERKKTR(IMGS, innerpad=1, outterpad=0, donut_width=6, min_outline_length=100, cell_distance_th=100.0, mp_threads=14)
    erkktr.create_donuts(cells, EmbSeg)

    save_donuts(erkktr, path_save, embcode+'_KO')
    
## TO DO: show errors or warnings when donuts are too big for the given data. Either that or delete problematic cells
