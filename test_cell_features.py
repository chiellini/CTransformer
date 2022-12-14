
def main():

    #  Post process on binary segmentation. Group them into closed 3D cells
    if integrated_args.get_cell:
        # read the binary segmentation in segMemb folder and process them
        membrane2cell(integrated_args)

    #  Combine labels based on dividing cells
    if integrated_args.tp_combine:
        print("Begin combine division based on TP...\n")
        combine_cells(integrated_args)

    if integrated_args.shape_analysis:
        print("Begin collect cell shape information to do cell shape statistics...\n")
        shape_analysis_func(integrated_args)

    if integrated_args.get_volume_var:
        print("Begin collect variations of volume and surface")
        generate_qc(integrated_args)

    if integrated_args.gui_data:
        print("Begin generate GUI data")
        generate_gui_data(integrated_args)
if __name__ == '__main__':
    main()