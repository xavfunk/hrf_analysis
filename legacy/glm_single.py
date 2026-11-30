from glmsingle.glmsingle import GLM_single
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import nibabel as nib
from fnmatch import fnmatch
from nilearn import surface
import math

def load_surfaces(paths, runs, n_stabilization):
    all_surfaces = []

    for run in runs:
        # select the two hemispheres per run
        # TODO circumvent 0-indexing len=1 list with any() + pattern 
        # print(paths)
        path_run_lh = [path for path in paths if fnmatch(path, f"*run-{run}*hemi-L*")][0]
        path_run_rh = [path for path in paths if fnmatch(path, f"*run-{run}*hemi-R*")][0]
        print(f"Loading run {run} in hemi L: {path_run_lh}")
        print(f"Loading run {run} in hemi R: {path_run_rh}")
        # load them and stack them
        whole_surface = np.vstack([surface.load_surf_data(path_run_lh), 
                                   surface.load_surf_data(path_run_rh)])
        
        ## reshape from xt to xyzt
        # empty dims 
        # whole_surface = np.expand_dims(whole_surface, 1)
        # whole_surface = np.expand_dims(whole_surface, 1)
        
        # cube
        # find next cube root
        next_cbrt = math.ceil(np.cbrt(whole_surface.shape[0]))
        to_pad = next_cbrt**3 - whole_surface.shape[0]

        # add empty timeseries to allow for making a cube
        whole_surface = np.vstack([whole_surface, 
                                   np.zeros((to_pad, whole_surface.shape[1]))])
        print(whole_surface.shape)
        
        whole_surface = whole_surface.reshape(next_cbrt,
                                              next_cbrt,
                                              next_cbrt,
                                              whole_surface.shape[1])

        # add to result
        all_surfaces.append(whole_surface[:,:,:,n_stabilization:])

    return all_surfaces    

if __name__ == '__main__':
    # main()
    sub = '10'
    ses = '03'
    task = 'CTS'
    # task = 'HRF'
    # space = 'T1w'
    space = 'epi_1.7mm'
    # space = 'fsnative'
    stimdur = 267 if task == 'CTS' else 1600

    root = '/data1/projects/dumoulinlab/Lab_members/Xaver/sm-ND'
    
    to_prepped = f'derivatives/aot_prep/sub-{sub}/ses-{ses}/func'
    n_stabilization = 4 # how many volumes to remove due to stabilization of B0
    
    runs = list(range(1, 7)) if task == 'CTS' else list(range(1,3))
    total_runs = len(runs)

    bold_paths = []

    for run in runs:
        # select the scans
        if 'fs' in space:
            # surface
            for hemi in ['L', 'R']:
                file_name = f'sub-{sub}_ses-{ses}_task-{task}_rec-nordic_run-{run}_space-{space}_hemi-{hemi}_part-mag_bold.func.gii'

                bold_path = os.path.join(root, to_prepped, file_name)
                bold_paths.append(bold_path)
        else:
            # file_name = f'sub-{sub}_ses-{ses}_task-CTS_rec-nordic_run-{str(run).zfill(2)}_space-T1w_desc-preproc_part-mag_bold.nii.gz'
            file_name = f'sub-{sub}_ses-{ses}_task-{task}_rec-nordic_stc_run-{str(run).zfill(2)}_part-mag_bold_space-{space}.nii.gz'
            bold_path = os.path.join(root, to_prepped, file_name)
            bold_paths.append(bold_path)

    print(f'found {len(bold_paths)} images')
    print(bold_paths)
    print('loading images...')
    # no cutting
    # bold_xyzts = [nib.load(path).get_fdata() for path in bold_paths]
    if 'fs' in space:
        # cutting first n_stabilization
        bold_xyzts = load_surfaces(bold_paths, runs, n_stabilization)
    else:
        # cutting first n_stabilization
        # bold_xyzts = [nib.load(path).get_fdata()[:,:,:,n_stabilization:] for path in bold_paths]
        
        # no cutting (if using stc'ed scans)
        bold_xyzts = [nib.load(path).get_fdata()[:,:,:,:] for path in bold_paths]
    
    print(f"Shapes of loaded images (n={len(bold_xyzts)}):")
    [print(bold_img.shape) for bold_img in bold_xyzts]

    ## masking (uncomment to apply brain mask)
    # # load brain mask
    # mask_name = f'sub-{sub}_ses-{ses}_task-CTS_run-{run}_space-T1w_desc-brain_mask.nii.gz'
    # mask_path = os.path.join(root, to_prepped, mask_name)
    # mask_data = nib.load(mask_path).get_fdata()
    
    # # set nonbrain to 0
    # for img in bold_xyzts:
    #     img[mask_data == 0] = 0
    to_designs = f'derivatives/design_matrices'

    designs = np.load(os.path.join(root, to_designs, f"sub-{sub}",f"ses-{ses}", f'sub-{sub}_ses-{ses}_task-{task}_dms.npy'))
    print(f'loaded designs with shape {designs.shape}')

    # ## idiosyncratic cutting
    # # cut out all up to run_start
    # designs = designs[run_start-1:, :, :]
    # # print(designs.shape)
    # # print(np.sum(designs))
    # cut out 0-dur trials (not explicitly given to GLMsingle)
    if task == 'CTS':
        designs = designs[:total_runs, :, 1:]

    # cur out all 'small' trials: dur_0, 2, 4, 8
    # cut out first 4 acquisitions
    designs = designs[:, n_stabilization:, :]
    # DEBUG LOCALIZER: add an empty column
    # empty = np.zeros((designs.shape[0],designs.shape[1],2))
    # empty[:,:,0] = designs[:,:,0]
    # designs = empty
    ## indeces for cutting according to const/var trial designs
    # indeces_const = [0, 2, 4, 6]
    # indeces_var = [1, 3, 5, 7, 8]
    ## indeces for 'good' runs according to initial results
    # indeces_good = [0, 1, 3, 4, 7, 8]

    # print('cutting to indeces of var runs only')
    # designs = designs[indeces_var]
    # bold_xyzts = [bold_xyzts[i] for i in indeces_var]

    # print('cutting to indeces of const runs only')
    # designs = designs[indeces_const]
    # bold_xyzts = [bold_xyzts[i] for i in indeces_const]

    # print('cutting to indeces of good runs only')
    # print('good_indeces: f{indices_good}')
    # designs = designs[indeces_good]
    # bold_xyzts = [bold_xyzts[i] for i in indeces_good]

    # # print(f'cut designs to shape {designs.shape}')
    # # make list
    designs = [design for design in designs]
    [print(f"design shape {design.shape}, sum {np.sum(design)}") for design in designs]
    [print(f"bold shape {bold.shape}") for bold in bold_xyzts]
    # [print(f"bold img {bold}") for bold in bold_xyzts]


    # plt.imshow(designs[:,:,0])
    # plt.show()

    ###### run ######
    output_dir = os.path.join(root, 'derivatives', 'glm_single', f'{sub}', f'{ses}', f'task-{task}_dur-{stimdur}ms_nruns-{total_runs}_space-{space}', 'out')
    figure_dir = os.path.join(root, 'derivatives', 'glm_single', f'{sub}', f'{ses}', f'task-{task}_dur-{stimdur}ms_nruns-{total_runs}_space-{space}', 'figs')
    print(output_dir)
    print(figure_dir)
    os.makedirs(output_dir, exist_ok = True)
    os.makedirs(figure_dir, exist_ok = True)

    # running python GLMsingle involves creating a GLM_single object
    # and then running the procedure using the .fit() routine
    # set modelmd as full set of single trial regressors
    print('Running GLM_single')

    glmsingle_obj = GLM_single()
    glmsingle_obj.fit(
        design=designs,
        data=bold_xyzts,
        stimdur=stimdur/1000, # /1000 conversion ms to s
        tr=1.6,
        outputdir=output_dir,
        figuredir=figure_dir,
    )
