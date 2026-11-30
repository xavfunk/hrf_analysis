import os
import fnmatch

import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import cortex
from nilearn import surface
from stats_marcus import dag_detrending, dag_psc
from pathlib import Path

import nideconv
from matplotlib import cm
from sklearn.model_selection import LeaveOneOut
import re

## predicted from DN model
trial_values = {"dur_0" : 0.2,
         "dur_2" : 2.08,
         "dur_4" : 2.57,
         "dur_8" : 3.14,
         "dur_16" : 3.74,
        # "dur_267-isi_0" : 4.47,
         "dur_32" : 4.47, 
         "dur_64" : 5.54,
         "isi_2" : 4.50,
         "isi_4" : 4.53,
         "isi_8" : 4.61,
         "isi_16" : 4.80,
         "isi_32" : 5.25,
         "isi_64" : 6.21}

trials = ["dur_0", "dur_2", "dur_4", "dur_8", "dur_16", "dur_32", "dur_64", "isi_64"]





def load_files(sub, ses, rec, deriv_folder, space = 'T1w', tasks = ['HRF', 'CTS'], anat_other_session = None):
    """
    gets paths for all files functional + confs + masks split by task, anatomical 
    for a given sub, ses, rec in derivatives directory
    """
    
    session_folder = os.path.join(deriv_folder, 'aot_prep', f"sub-{sub}", f"ses-{ses}")

    # get all files in func folder
    all_files_func = os.listdir(os.path.join(session_folder, 'func'))
    # print(all_files_func)

    task_runs = {}
    # task_confs = {}
    # task_masks = {}
    task_dms = {}
    

    # parse for task files in desired sub, ses, space
    for task in tasks:
        print(f"looking for task {task} in sub {sub}, ses {ses}, space {space}:")

        if 'fs' in space:
            # surface
            # for hemi in ['lh', 'rh']:
            # file_name = f'sub-{sub}_ses-{ses}_task-{task}_rec-{rec}_run-{run}_space-{space}_hemi-{hemi}_part-mag_bold.func.gii'
            task_runs[task] = [file for file in all_files_func if fnmatch.fnmatch(file, f'*_task-{task}_rec-{rec}_*part-mag_bold_space-{space}*.mgz')] # both hemis directly
            # bold_path = os.path.join(root, to_prepped, file_name)
            # bold_paths.append(bold_path)

        else:
            task_runs[task] = [file for file in all_files_func if fnmatch.fnmatch(file, f'*_task-{task}_rec-{rec}_*part-mag_bold_space-{space}.nii.gz')]
        # task_confs[task] = [file for file in all_files_func if fnmatch.fnmatch(file, f'*task-{task}_rec-{rec}_*desc-confounds_part-mag_timeseries.tsv')]
        # task_masks[task] = [file for file in all_files_func if fnmatch.fnmatch(file, f'*task-{task}_rec-{rec}_*space-{space}_desc-preproc_part-mag_mask.nii.gz')]
        task_dms[task] = np.load(os.path.join(deriv_folder, 'design_matrices', f'sub-{sub}', f'ses-{ses}', f'sub-{sub}_ses-{ses}_task-{task}_dms.npy'))
        
        print(f"found {len(task_runs[task])} runs")
        
        task_runs[task].sort()
        # task_confs[task].sort()
        # task_masks[task].sort()

    # # get anatomical 
    # if anat_other_session is not None:
    #     ses = anat_other_session

    # session_folder = os.path.join(deriv_folder, 'fmriprep', f"sub-{sub}", f"ses-{ses}")
    # anat = os.path.join(session_folder, 'anat', f'sub-{sub}_ses-{ses}_acq-MP2RAGE_desc-preproc_T1w.nii.gz')

    # return task_runs, task_confs, task_masks, task_dms, anat
    return task_runs, task_dms


def plot_extracted_timeseries(time_series, dms, scale = False, save = False, out_dir = None):
    
    run_idxs, tr_idxs, trial_idxs = np.where(dms==1)
    dms_scaled = dms.copy()
    if scale:
        for run, tr, trial in zip(run_idxs, tr_idxs, trial_idxs):
            dms_scaled[run, tr, trial] = dms_scaled[run, tr, trial] * trial_values[trials[trial]]

    dms_scaled = dms_scaled.sum(-1)

    fig, axes = plt.subplots(len(time_series), figsize = (9, 3*len(time_series)))
    
    for i, ts, in enumerate(time_series):
        axes[i].plot(ts.flatten())
        axes[i].set_title(f'run 0{i+1}')
        # add events
        ax_twin = axes[i].twinx()  # instantiate a second axes that shares the same x-axis
        ax_twin.vlines(np.where(dms_scaled[i])[0], 0, dms_scaled[i][np.where(dms_scaled[i])[0]], color = 'red')
        
    fig.suptitle(f"signals extracted from mask at thres {thres}")
    plt.tight_layout()
    # plt.show()

    if save:
        if out_dir is not None:
            plt.savefig(os.path.join(out_dir, f'extracted_time_series_sub-{sub}_ses-{ses}_thres-{thres}.png'), facecolor='white', transparent=False)
        else:
            print("You want to save the figure, but no output directory (out_dir) is specified")

def get_idx_from_dms(dms):

    if type(dms) == dict:
        # if dms is a dict ther are several tasks, return dicts
        run_idxs = {}
        tr_idxs = {}
        trial_idxs = {} 

        for key, dm in dms.items():
            run_idxs[key], tr_idxs[key], trial_idxs[key] = np.where(dm==1)
        
        return run_idxs, tr_idxs, trial_idxs
    
    else:
        # else, no need to wrap into a dict, return directly
        run_idxs, tr_idxs, trial_idxs = np.where(dms==1)

        return run_idxs, tr_idxs, trial_idxs


def perform_epoching(time_series, run_idxs, tr_idxs, trial_idxs, win_before=5, win_after=12):
    '''
    epochs a set of time series around trial_idxs with the specified window
    '''

    trial_epochs = {}

    for i, trial_type in enumerate(trials):
        # get trial_idxes
        trial_idx = np.where(trial_idxs == i)[0]
        # print("trials: ", trial_idx)
        tr_idx = tr_idxs[trial_idx]# - 4
        # print("trs:    ", tr_idx)
        run_idx = run_idxs[trial_idx]
        
        epochs = np.zeros((len(tr_idx), win_before + win_after))
        
        for j, (tr_id, run) in enumerate(zip(tr_idx, run_idx)):
            # generate epoch indeces
            epoch_idxs = np.arange(tr_id - win_before, tr_id + win_after, dtype = int)

            # get and de-mean individual epochs            
            epochs[j] = time_series[run].flatten()[epoch_idxs] - time_series[run].flatten()[epoch_idxs].mean()
            
        trial_epochs[trial_type] = epochs 

    return trial_epochs

def plot_epochs(trial_epochs, thres, z_mask_img=None, save = False, out_dir=None):
    fig, axes = plt.subplots(2, 7, figsize = (12, 6))

    for i in range(axes.shape[0]):
        # print(i)
        if i == 0:
            for j in range(axes.shape[1]):
                axes[i,j].plot(trial_epochs[trials[j]].T, color = 'grey', alpha = .2)
                axes[i,j].plot(trial_epochs[trials[j]].T.mean(1), color = 'blue')
                axes[i,j].set_title(trials[j])
        
        if i == 1:
            for j in range(axes.shape[1]):
                if j == 0:
                    # fixing iti_0 (dur_32, 267 ms)
                    axes[i,j].plot(trial_epochs[trials[5]].T, color = 'grey', alpha = .2)
                    axes[i,j].plot(trial_epochs[trials[5]].T.mean(1), color = 'blue')
                    axes[i,j].set_title('isi_0')
                    
                else:
                    axes[i,j].plot(trial_epochs[trials[j+6]].T, color = 'grey', alpha = .2)
                    axes[i,j].plot(trial_epochs[trials[j+6]].T.mean(1), color = 'blue')
                    axes[i,j].set_title(trials[j+6])

    for ax in axes.flatten():
        ax.set_ylim(-1.5, 2)
    if z_mask_img:
        fig.suptitle(f'Epoch-averaged responses of {int(z_mask_img.get_fdata().sum())} voxels best predicted by localizer with z_score > {thres}, sub-{sub}_ses-{ses}')
    else:
        fig.suptitle(f'Epoch-averaged responses of voxels best predicted by localizer with z_score > {thres}, sub-{sub}_ses-{ses}')

    fig.gca().set_facecolor("white")
    plt.tight_layout()
    # plt.show()

    # save
    if save:
        plt.savefig(os.path.join(out_dir, f'epoch_avg-sub-{sub}_ses-{ses}_thres-{thres}.png'), facecolor='white', transparent=False)

def setup_deconvolution(time_series, dms, n_stabilization, n_regressors = 15, TR=1.6, win_before=5, win_after=12, plot_dms = False, ):
    
    # cut and stack
    dms_cut = dms[:, n_stabilization:, :]
    design_stacked = dms_cut.reshape(dms_cut.shape[0]*dms_cut.shape[1], dms_cut.shape[2])

    time_series_cut = [ts[n_stabilization:] for ts in time_series]
    ts_stacked = np.vstack(time_series_cut)

    # plot dms if desired
    if plot_dms:
        cols = 2
        rows = dms_cut.shape[0] // 2

        if dms_cut.shape[0] % cols != 0:
            rows += 1

        fig, axes = plt.subplots(rows,cols, figsize = (16, 12 * rows))
        for i, ax in enumerate(axes.flatten()):
            ax.imshow(dms_cut[i], aspect = .1)
        fig.suptitle("Design_matrices before stacking and setting up FIR regressors")
        plt.show()
        plt.clf()

    # set up response fitter
    rf = nideconv.ResponseFitter(input_signal=ts_stacked.flatten(),
                        sample_rate=1/TR,)

    # onsets need to be in tr-space
    for j, event_name in enumerate(trials):
        print(event_name)
        # print(np.where(design_stacked[:,j])[0]*TR)
        rf.add_event(event_name = event_name, onsets = np.where(design_stacked[:,j])[0]*TR,
                    basis_set='fir', interval = [-win_before*TR, win_after*TR], n_regressors = n_regressors)# durations = [.8]* 12)

    if plot_dms:
        # plot_design_matrix(rf.X)
        fig, ax = plt.subplots(figsize = (4 * dms_cut.shape[0], 24))
        ax.imshow(rf.X.values, aspect = .1, interpolation = None)
        plt.show()
        plt.clf()
    
    return rf

def plot_model_fit(rf, time_series, save=False, TR = 1.6, n_stabilization=4, run = None, out_dir = None):
    for i in range(len(time_series)):
        ax = rf.plot_model_fit(xlim = (226*1.6 * i, 226*1.6 * (i+1)))
        ax.set_title(f"Deconvolution model fit, sub {sub} ses {ses} at threshold {thres}")
            
    # plt.show()
    if save:
        plt.savefig(os.path.join(out_dir, f'decon_model_fit-sub-{sub}_ses-{ses}_thres-{thres}_run-{run}.png'), facecolor='white', transparent=False)

def plot_side_by_side(rf, time_series, save=False, TR = 1.6, n_stabilization=4, out_dir = None):
    tcs = rf.get_timecourses(melt = True, oversample= True)
    
    fig, axs = plt.subplots(1, 2, figsize = (12, 6))
    for idx, trial_type in enumerate(trials):
        
        if 'dur' in trial_type:
            axs[0].plot(np.linspace(0,17,17), tcs[tcs['event type'] == trial_type].value, color = cm.cool(idx/7))
        else:
            idx = idx - 7
            axs[1].plot(np.linspace(0,17,17), tcs[tcs['event type'] == trial_type].value, color = cm.cool(idx/6))
    axs[0].legend(trials[:7], )
    axs[1].legend(trials[7:], )
    for ax in axs: 
        ax.set_ylim(-1.8, 3.5)
    #     pass

    fig.suptitle(f"Deconvolved responses, sub {sub} ses {ses} at threshold {thres}")

    plt.tight_layout()

    if save:
        plt.savefig(os.path.join(out_dir, f'decon_results_side_by_side-sub-{sub}_ses-{ses}_thres-{thres}.png'), facecolor='white', transparent=False)

def plot_results(trial_epochs, rf, save = False, out_dir = None):
    tcs = rf.get_timecourses(melt = True, oversample= True)

    fig, axes = plt.subplots(2, 7, figsize = (12, 6))

    for i in range(axes.shape[0]):
        
        if i == 0:
            for j in range(axes.shape[1]):
                axes[i,j].plot(trial_epochs[trials[j]].T, color = 'grey', alpha = .2)
                axes[i,j].plot(trial_epochs[trials[j]].T.mean(1), color = 'blue')
    #             print(np.linspace(0,17,17).shape)
    #             print(tcs[tcs['event type'] == trials[j]].value.unique().shape)
                axes[i,j].plot(np.linspace(0,20,20), tcs[tcs['event type'] == trials[j]].value, color = 'red')

                axes[i,j].set_title(trials[j])
        
        if i == 1:
            for j in range(axes.shape[1]):
                if j == 0:
                    # fixing iti_0 (dur_32, 267 ms)
                    axes[i,j].plot(trial_epochs[trials[5]].T, color = 'grey', alpha = .2)
                    axes[i,j].plot(trial_epochs[trials[5]].T.mean(1), color = 'blue', label = 'epoch_avg')
                    axes[i,j].plot(np.linspace(0,20,20), tcs[tcs['event type'] == trials[5]].value, color = 'red', label = 'deconv')

                    axes[i,j].set_title('isi_0')
                    
                else:
                    axes[i,j].plot(trial_epochs[trials[j+6]].T, color = 'grey', alpha = .2)
                    axes[i,j].plot(trial_epochs[trials[j+6]].T.mean(1), color = 'blue')
                    axes[i,j].plot(np.linspace(0,20,20), tcs[tcs['event type'] == trials[j+6]].value, color = 'red')

                    axes[i,j].set_title(trials[j+6])

    for ax in axes.flatten():
        if np.max(tcs[tcs['event type'] == 'dur_64'].value) < 2.8:
            y_lim = 2.8
        elif np.max(tcs[tcs['event type'] == 'dur_64'].value) < 3.5:
            y_lim = 3.5
        else:
            y_lim = np.max(tcs[tcs['event type'] == 'dur_64'].value) + .2

        ax.set_ylim(-1.8, y_lim)
        ax.vlines(6, -1.8, y_lim)
        ax.vlines(6+2, -1.8, y_lim, color = 'red')
        ax.vlines(6+10, -1.8, y_lim, color = 'red')

    
    # TODO implement with z_mask_image
    # fig.suptitle(f'Epoch-averaged responses of {int(z_mask_img.get_fdata().sum())} voxels at thres = {thres} vs deconvolved responses')
    fig.suptitle(f'Epoch-averaged responses of voxels at thres = {thres} vs deconvolved responses')
    
    fig.gca().set_facecolor("white")
    plt.tight_layout()
    fig.legend()

    if save:
        plt.savefig(os.path.join(out_dir, f'epoch_avg_decon_sub-{sub}_mask-loc-{thres}.png'), facecolor='white', transparent=False)



def index_rf_design(i, full_rf_design_matrix, TRs_after_cut = 226):
    # index the full rf design with the left-out index to get its design matrix
    from_idx = 226 * i
    to_idx = 226 * (i+1)
        
#     print(from_idx)
#     print(to_idx)
    
    # reset index, then cut, then put time back as an index 
    cut_design = full_rf_design_matrix.reset_index()[from_idx:to_idx].set_index('time')

    # verify length
    assert len(cut_design) == TRs_after_cut, f"length of cut design is unexpected: {len(cut_design)} instead of: {TRs_after_cut}"

    return cut_design


def calculate_r2(y, y_hat):
    sum_residuals2 = np.sum((y-y_hat)**2)
    total_sum2 = np.sum((y-np.mean(y))**2)
    
    return (1 - sum_residuals2/total_sum2).values

# def calcu

def calculate_cv_r2_across_thresholds(sub, ses, thresholds, nruns, repeats_per_nruns):

    """
    nruns: iterable of nruns 
    repeats_per_nruns: iterable of repeats per nruns 
    """
    all_r2_dfs = []
    for thres in thresholds:
        # for n_runs, n_repeats in [(3, 3), (4, 3), (5, 2), (6, 2), (10,1)]:
        all_r2 = []
        all_n_runs = []
        all_repeats = []
        all_folds = []
        all_thres = []

        for n_runs, n_repeats in zip(nruns, repeats_per_nruns):
            print(f"n_runs {n_runs}")
            
            this_run_r2 = []

            files = os.listdir(os.path.join(deriv_folder, 'timeseries'))

            time_series_file = [file for file in files if fnmatch.fnmatch(file,f'sub-{sub}_ses-{ses}_timeseries-extracted_thres-{thres}*.npy')]
            time_series = np.load(os.path.join(deriv_folder, 'timeseries', time_series_file[0]))
            print(time_series.shape)

            for j in range(n_repeats):
                print(f"repeat {j}")
                # select n runs randomly
                random_indeces = np.random.choice(np.arange(time_series.shape[0]), n_runs, False)
                random_indeces.sort()

                random_runs = time_series[random_indeces] # indexing all runs with this
                random_dms = task_dms[task][random_indeces]

                # set up full model for this random set (simply for its design matrix later on)
                full_rf_model = setup_deconvolution(random_runs, random_dms, n_stabilization, n_regressors = 15, plot_dms = False)

                # set up LOOCV on them
                loo = LeaveOneOut()
                loo.get_n_splits(random_runs)
                
                for i, (train_idx, test_idx) in enumerate(loo.split(random_runs)):
                    print(f"Fold {i}")
                    print(f'Train: {train_idx}')
                    print(f'Test: {test_idx}')    
                    # set up model on training set
                    rf_fold = setup_deconvolution(random_runs[train_idx], random_dms[train_idx], n_stabilization, n_regressors = 15, plot_dms = False)
                    rf_fold.fit()
                    # rf_fold.ridge_regress()
                    
                    
                    # cut out left out design from full design matrix
                    cut_design = index_rf_design(test_idx[0], full_rf_model.X)

                    # predict left out run
                    # pred = rf_fold.predict_from_design_matrix(cut_design)
                    pred = cut_design.dot(rf_fold.betas)

                    # calculate r2 of that prediction
                    loo_r2 = calculate_r2(random_runs[test_idx, n_stabilization:, :].reshape(226, 1), pred)
                    
                    # keep track of left-out r2
                    print(loo_r2)
                    # this_run_r2.append(loo_r2[0])

                    all_r2.append(loo_r2[0])
                    all_n_runs.append(n_runs)
                    all_repeats.append(i)
                    all_folds.append(j)
                    all_thres.append(thres)

        all_r2_dfs.append(pd.DataFrame({"r2":all_r2, "n_runs":all_n_runs, "repeat":all_repeats, 'fold' : all_folds, 'thres':all_thres}))
    
    return pd.concat(all_r2_dfs)
    
def load_clean_concat_surfs(files, deriv_folder, sub, ses):
    full_surfs = {}

    ## find unique runs
    runs = set()
    for file in files:
        match = re.search(r"run-\d+", file)
        if match:
            runs.add(match.group())

    print(f'found runs: {runs}')

    for run in runs:
        hemis = []
        for hemi in ['hemi-lh', 'hemi-rh']:
            path_dir = Path(deriv_folder) / 'aot_prep' / f'sub-{sub}' / f'ses-{ses}' / 'func'
            to_load = [file for file in files if (run in file) and (hemi in file)][0]
            
            # load 
            print(path_dir / to_load)
            data = surface.load_surf_data(path_dir / to_load)
            print(f"loaded data of shape {data.shape} from {to_load}")

            # detrend
            print("detrending data")
            detrended = dag_detrending(data, detrend_method = 'poly', detrend_param =3, baseline_pt = 10)

            hemis.append(detrended)

        print("concatenating hemispheres")
        full_surf = np.concatenate([hemis[0], hemis[1]], axis=0)
        print(f"full brain shape: {full_surf.shape}")
        full_surfs[run] = full_surf
    
    return full_surfs

"""
loading surfs
        path_run_lh = [path for path in paths if fnmatch(path, f"*run-{run}*hemi-L*")][0]
        path_run_rh = [path for path in paths if fnmatch(path, f"*run-{run}*hemi-R*")][0]
        print(f"Loading run {run} in hemi L: {path_run_lh}")
        print(f"Loading run {run} in hemi R: {path_run_rh}")
        # load them and stack them
        whole_surface = np.vstack([surface.load_surf_data(path_run_lh), 
                                   surface.load_surf_data(path_run_rh)])
"""

if __name__ == "__main__":
    # import seaborn as sns
    sns.set_context("talk")
    ## setting parameters
    sub = '10'
    ses = '02'
    rec = 'nordic_stc'
    space = 'fsnative' #'epi_1.7mm'
    # tasks = ['HRF', 'CTS']
    tasks = ['HRF']
    auc_method = 'norm'
    # tasks = ['HRF']
    # thresholds = [3.5, 5, 6.5, 8, 9.5, 11, 12.5, 14]
    thresholds = [3.5, 6.5, 9.5]
    thresholds = []

    # thresholds = [6.5]
    # thresholds = [8, 11, 14]
    # thresholds = []
    # rois = ['V1', 'V2', 'V3', 'V3AB', 'hV4', 'VO', 'LO', 'TO', 'IPS']
    # rois = ['V1']
    rois = []


    roi_verts_indeces = cortex.utils.get_roi_verts(f'sub-{sub}', mask=False, ) # get indeces of rois for concatenated hemis

    colorwheel = sns.color_palette('plasma', 9)
    
    scale_plot = 'apart' # together, apart
    
    TR = 1.6
    n_stabilization = 0 if 'stc' in rec else 4
    n_best_voxels = 500

    win_before = 2
    win_after = 11    
    # win_before = 10
    # win_after = 25

    # load files
    bids_root = f'/data1/projects/dumoulinlab/Lab_members/Xaver/sm-ND'
    deriv_folder = os.path.join(bids_root, 'derivatives') 
    # fig_dir = os.path.join(deriv_folder, 'figures', f'sub-{sub}')
    fig_dir = os.path.join(deriv_folder, 'figures', f'sub-{sub}', 'ROI-wise')

    os.makedirs(fig_dir, exist_ok = True) 

    task_runs, task_dms = load_files(sub, ses, rec, deriv_folder, tasks = tasks, space=space)

    for key, val in task_dms.items():
        task_dms[key] = val[:, 4:, :] # cutting out n_stab here only for dms

    print(task_dms)
    print(task_runs)
    print(task_dms[tasks[0]].shape)


    # load confound tables
    # conf_tables = [pd.read_csv(conf, sep = '\t').fillna(0) for conf in confs]

    run_idxs = {}
    tr_idxs = {}
    trial_idxs = {} 
    
    run_idxs, tr_idxs, trial_idxs = get_idx_from_dms(task_dms)

##############3

    ## test for one roi
    roi_v1 = roi_verts_indeces['V1']

    full_surfs = load_clean_concat_surfs(task_runs['HRF'], deriv_folder, sub, ses)
    print(full_surfs)
    v1 = [full_surfs[run][roi_v1] for run in ['run-01', 'run-02']]
    # v1 = [full_surfs[run][roi_v1] for run in ['run-01', 'run-02', 'run-03', 'run-04', 'run-05', 'run-06']]
    
    print(v1)
    print(v1[0].shape) # (n_verts, n_timepoints)
    
    # cut and stack
    dms = task_dms['HRF']
    dms_cut = dms

    design_stacked = dms_cut.reshape(dms_cut.shape[0]*dms_cut.shape[1], dms_cut.shape[2])
    print(design_stacked.shape)
    # time_series_cut = [ts[n_stabilization:] for ts in time_series]
    full = [full_surfs[run] for run in ['run-01', 'run-02']]
    # full = [full_surfs[run] for run in ['run-01', 'run-02', 'run-03', 'run-04', 'run-05', 'run-06']]
    ts_stacked = np.hstack(v1)
    # ts_stacked = np.hstack(full)
    print(f"ts_stacked: {ts_stacked.shape}")
    print(f"ts_stacked: {ts_stacked.T.mean(axis = 1).shape}")

    # set up response fitter
    rf = nideconv.ResponseFitter(input_signal=ts_stacked.T, #.flatten(),
                        sample_rate=1/TR,)

    # onsets need to be in tr-space
    print(np.where(design_stacked[0])[0]*TR)
    # for j, event_name in enumerate(trials):

    # for j, event_name in enumerate(trials):
    #     rf.add_event(event_name = event_name, onsets = np.where(design_stacked[:,j])[0]*TR,
    #                 basis_set='fir', interval = [-win_before*TR, win_after*TR], n_regressors = win_before + win_after)# durations = [.8]* 12)

    rf.add_event(event_name = 'HRF_1600ms', onsets = np.where(design_stacked)[0]*TR,
                    basis_set='fir', interval = [-win_before*TR, win_after*TR], n_regressors = win_before + win_after)# durations = [.8]* 12)

    print(rf.X.values.shape)

    # plot_design_matrix(rf.X)
    fig, ax = plt.subplots(figsize = (4 * dms_cut.shape[0], 24))

    # plotting design    
    # ax.imshow(rf.X.values, aspect = .1, interpolation = None)
    # plt.show()
    # plt.clf()    

    # rf.fit()
    rf.ridge_regress()
    print(rf.betas)
    print(rf.get_rsq())
    print(rf.get_rsq().max())
    print(rf.get_rsq().shape)

    print(rf.__dict__)
    print(rf.events)
    # preds = rf.predict_from_design_matrix(melt=True)
    preds = rf.predict_from_design_matrix(melt=False)
    print(preds.shape)
    # rf.plot_model_fit()

    fig, ax = plt.subplots(figsize = (8, 4))
    mean_signal = ts_stacked.mean(axis = 0)

    ax.plot(preds.values.mean(axis = 1)[:156])
    ax.plot(mean_signal[:156])
    plt.show()
    plt.clf()
    
    fig, ax = plt.subplots(figsize = (8, 4))
    
    betas = rf.betas.values.mean(axis = 1)
    yerr = rf.betas.values.std(axis = 1)



    x = np.arange(len(betas))
    ax.errorbar(x = x, y = betas, yerr = yerr)
    plt.show()
    ## save stuff
    # out = Path(deriv_folder) / 'nideconv' / f'sub-{sub}' / f'ses-{ses}'
    # os.makedirs(out, exist_ok=True)
    # with open(out / f'sub-{sub}_ses-{ses}_task-{tasks[0]}_deconv-betas_full_win-{win_before}-{win_after}.pkl', 'wb') as f:
    #     pickle.dump(rf.betas, f)
    
    # with open(out / f'sub-{sub}_ses-{ses}_task-{tasks[0]}_deconv-r2_full_win-{win_before}-{win_after}.pkl', 'wb') as f:
    #     pickle.dump(rf.get_rsq(), f)

    # with open(out / f'sub-{sub}_ses-{ses}_task-{tasks[0]}_deconv-preds_full_win-{win_before}-{win_after}.pkl', 'wb') as f:
    #     pickle.dump(preds, f)

    # with open(out / f'sub-{sub}_ses-{ses}_task-{tasks[0]}_deconv-fitter_full_win-{win_before}-{win_after}.pkl', 'wb') as f:
    #     pickle.dump(rf, f)

#####################3

    # print(rf.get_t_value_timecourses())
    # rf.plot_model_fit()
    # tcs = rf.get_timecourses(melt = False, oversample= None)
    # print(tcs.shape)
    # print(tcs.shape)
    # plt.show()
    # fig, ax = plt.subplots()
    # for i in range(len(trials)):
    #     ax.plot(tcs[tcs['event type'] == trials[i]].time, tcs[tcs['event type'] == trials[i]].value, label = trials[i])
    # y_lim = ax.get_ylim()
    # ax.vlines(0, y_lim[0], y_lim[1])
    # ax.vlines(2*TR, y_lim[0], y_lim[1], color = 'red')
    # ax.vlines(10 * TR, y_lim[0], y_lim[1], color = 'red')

  
    # print(get_idx_from_dms(task_dms))
    # print(get_idx_from_dms(task_dms['CTS']))

    #### Threshold-wise ####
    # TODO wrap in function(s)
    thresholds = []
    for thres in thresholds: 
        # TODO load z_mask for given threshold
        for task in tasks:
            print(f"processing threshold {thres}, task {task}")
            # load extracted timeseries
            try:
                files = os.listdir(os.path.join(deriv_folder, 'timeseries'))
                # if sub =='004':
                time_series_file = [file for file in files if fnmatch.fnmatch(file,f'sub-{sub}_ses-{ses}_task-{task}_timeseries-extracted_thres-{thres}*.npy')]
                    # time_series_file = [file for file in files if fnmatch.fnmatch(file,f'sub-{sub}_ses-{ses}_task-{task}_timeseries-extracted_thres-{thres}*.npy')]
                print(time_series_file)
                # elif sub == '005':
                #     # time_series_file = f"sub-{sub}_ses-{ses}_task-{task}_timeseries-extracted_thres-{thres}.npy"
                #     time_series_file = [file for file in files if fnmatch.fnmatch(file,f"sub-{sub}_ses-{ses}_task-{task}_timeseries-extracted_thres-{thres}.npy")]
                
                # else:
                #     print(f'no data for sub {sub}')
                time_series = np.load(os.path.join(deriv_folder, 'timeseries', time_series_file[0]))

            except FileNotFoundError:
                print(f"Did not find this timeseries {time_series_file}")
                continue
            
            # # plot extracted timeseries with events
            # # print(task_dms)
            # plot_extracted_timeseries(time_series, task_dms[task], scale=True, save = True, out_dir = fig_dir)
            # plt.clf()
            # # perform epoching
            # print(task_dms[task].sum())
            # # print(task_dms[task].sum())

            trial_epochs = perform_epoching(time_series, *get_idx_from_dms(task_dms[task]), win_before = win_before, win_after=win_after)
            # # print(trial_epochs)
            # # print(trial_epochs[trials[5]].T.mean(1))

            # plot_epochs(trial_epochs, thres)

            # perform deconv
            # setup
            rf = setup_deconvolution(time_series, task_dms[task], n_stabilization, n_regressors = 20, plot_dms = True, win_before = win_before, win_after=win_after)
            # fit
            rf.fit()
            # rf.ridge_regress()
            tcs = rf.get_timecourses(melt = True, oversample= True)

            fig, ax = plt.subplots()
            for i in range(len(trials)):
                ax.plot(tcs[tcs['event type'] == trials[i]].time, tcs[tcs['event type'] == trials[i]].value, label = trials[i])
            y_lim = ax.get_ylim()
            ax.vlines(0, y_lim[0], y_lim[1])
            ax.vlines(2*TR, y_lim[0], y_lim[1], color = 'red')
            ax.vlines(10 * TR, y_lim[0], y_lim[1], color = 'red')
            # plt.savefig(os.path.join(fig_dir, f'decon_for_AUC_sub-{sub}_ses-{ses}_thres-{thres}_2-10.png'), facecolor='white', transparent=False)
            
            plt.show()
            plt.clf()

            # fig, ax = plt.subplots()
            # for i in range(len(trials)):
            #     ax.plot(tcs[tcs['event type'] == trials[i]].time[6:16], tcs[tcs['event type'] == trials[i]].value[6:16])
            # y_lim = ax.get_ylim()
            # ax.vlines(0, -1.8, y_lim[1])
            # ax.vlines(TR, -1.8, y_lim[1], color = 'red')
            # ax.vlines(9 * TR, -1.8, y_lim[1], color = 'red')
            # plt.show()

            # print(len(tcs))
            # print(tcs.shape)
            # print(tcs)

            dur_aucs = []
            isi_aucs = []
            for i in range(len(trials)):

                # first method: using norm, also counting negative values
                if auc_method == 'norm':
                    auc = np.linalg.norm(tcs[tcs['event type'] == trials[i]].value[6+1:15])
                elif auc_method == 'sum':                
                # second method: negative values count as negative
                    auc = tcs[tcs['event type'] == trials[i]].value[6+1:10].sum()

                if i <= 6:
                    dur_aucs.append(auc)

                    if i == 5:
                        isi_aucs.append(auc)
                else:
                    isi_aucs.append(auc)
            fig, axes = plt.subplots(1,2, figsize = (16, 8))
            x_dur = np.array([0, 2, 4, 8, 16, 32, 64]) / 120 * 1000
            x_isi = np.array([0, 64]) / 120 * 1000
            axes[0].plot(x_dur, dur_aucs, marker = 'o')
            axes[1].plot(x_isi, isi_aucs, marker = 'o')
            axes[0].set_title('Duration conditions AUC')
            axes[1].set_title('ISI conditions AUC')
            ylim_dur = axes[0].get_ylim()
            ylim_isi = axes[1].get_ylim()
            ymax = max(ylim_dur[1], ylim_isi[1])
            axes[0].set_ylim(0, ymax)
            axes[1].set_ylim(0, ymax)

            axes[0].set_ylabel("area under curve [a.u.]")
            axes[1].set_ylabel("area under curve [a.u.]")
            axes[0].set_xlabel("duration time [ms]")
            axes[1].set_xlabel("isi time [ms]")
            
            # plt.savefig(os.path.join(fig_dir, f'AUC_sub-{sub}_ses-{ses}_thres-{thres}_2-10.png'), facecolor='white', transparent=False)
            
            plt.show()
            plt.clf()
            # np.save(os.path.join(deriv_folder, 'aucs', f'sub-{sub}', f'sub-{sub}_ses-{ses}_aucs-dur_roi-none_thres-{thres}_method-{auc_method}_scaling-none.npy'), dur_aucs)
            # np.save(os.path.join(deriv_folder, 'aucs', f'sub-{sub}', f'sub-{sub}_ses-{ses}_aucs-isi_roi-none_thres-{thres}_method-{auc_method}_scaling-none.npy'), isi_aucs)

            # rf.plot_model_fit()
            # rf.plot_timecourses()
            # plt.show()
            # plt.clf()

            for i in range(2):
                fig = rf.plot_model_fit(xlim = (226*1.6 * i, 226*1.6 * (i+1)))
                out_dir = fig_dir
                
                # plt.savefig(os.path.join(fig_dir, f'decon_model_fit-sub-{sub}_ses-{ses}_thres-{thres}_run-{i}.png'), facecolor='white', transparent=False)
            
            # plt.show()
            # plt.clf()

            # plot_side_by_side(rf, time_series, save = True, out_dir = fig_dir)
            # plt.show()
            # plt.clf()

            # # # plot results
            # plot_results(trial_epochs, rf, save = True, out_dir = fig_dir)
            # plt.show()
            # plt.clf()
    
    # rois = []
    # setup figures
    if rois != []:
        fig_dur, axes_dur = plt.subplots(3,3, figsize = (9,9))
        fig_isi, axes_isi = plt.subplots(3,3, figsize = (9,9))
        fig_decon, axes_decon = plt.subplots(3,3, figsize = (9,9))
        fig_norm, axes_norm = plt.subplots(1,2, figsize = (10,5))

    #### roi-wise ####
    for roi_i, roi in enumerate(rois):
        for task in tasks:
            print(f"processing roi {roi}, task {task}")
            # load extracted timeseries
            try:
                files = os.listdir(os.path.join(deriv_folder, 'timeseries', f'sub-{sub}', f'ses-{ses}'))
                print(files)
                if sub =='004':
                    time_series_file = [file for file in files if fnmatch.fnmatch(file,f'sub-{sub}_ses-{ses}_run-all_timeseries-extracted_space-fsnative_roi-{roi}_nbest-{n_best_voxels}_mean.npy')]
                    # time_series_file = [file for file in files if fnmatch.fnmatch(file,f'sub-{sub}_ses-{ses}_task-{task}_timeseries-extracted_thres-{thres}*.npy')]
                    print(time_series_file)
                elif sub == '005':
                    # time_series_file = f"sub-{sub}_ses-{ses}_task-{task}_timeseries-extracted_thres-{thres}.npy"
                    time_series_file = [file for file in files if fnmatch.fnmatch(file,f"sub-{sub}_ses-{ses}_task-{task}_timeseries-extracted_thres-{thres}.npy")]
                
                else:
                    time_series_file = [file for file in files if fnmatch.fnmatch(file,f'sub-{sub}_ses-{ses}_run-all_timeseries-extracted_space-fsnative_roi-{roi}_nbest-{n_best_voxels}_mean.npy')]
                    print(time_series_file)
                    print(f'no data for sub {sub}')
                time_series = np.load(os.path.join(deriv_folder, 'timeseries',f'sub-{sub}', f'ses-{ses}', time_series_file[0]))

            except FileNotFoundError:
                print(f"Did not find this timeseries {time_series_file}")
                continue
            
            # # plot extracted timeseries with events
            # # print(task_dms)
            # plot_extracted_timeseries(time_series, task_dms[task], scale=True, save = True, out_dir = fig_dir)
            # plt.clf()
            # # perform epoching
            print(task_dms[task].sum())

            # # print(task_dms[task].sum())

            trial_epochs = perform_epoching(time_series, *get_idx_from_dms(task_dms[task]), win_before = win_before, win_after=win_after)
            # # print(trial_epochs)
            # # print(trial_epochs[trials[5]].T.mean(1))

            # plot_epochs(trial_epochs, thres)

            # perform deconv
            # setup
            rf = setup_deconvolution(time_series, task_dms[task], n_stabilization, n_regressors = win_before + win_after, plot_dms = False, win_before = win_before, win_after=win_after)
            # fit            # print(rf.events.index.names)

            rf.fit()

            print(rf.__dict__)
            print(rf.events['dur_0'].__dict__)

            print(rf.events['dur_0'].__dict__['betas'].shape)
            print(rf.events['dur_0'].__dict__['betas'].index)

            print(rf.betas.head(50))
            print(rf.betas.index.names)
            print(rf.X.columns)

            # rf.ridge_regress()
            tcs = rf.get_timecourses(melt = True, oversample= True)
            roi_ax_decon = axes_decon.flatten()[roi_i]
            # fig, ax = plt.subplots()
            for i in range(len(trials)):
                roi_ax_decon.plot(tcs[tcs['event type'] == trials[i]].time, tcs[tcs['event type'] == trials[i]].value)
            
            if scale_plot == 'together':
                y_lim = axes_decon.flatten()[0].get_ylim()
            else:
                y_lim = roi_ax_decon.get_ylim()

            roi_ax_decon.vlines(0, y_lim[0], y_lim[1])
            roi_ax_decon.vlines(2*TR, y_lim[0], y_lim[1], color = 'red')
            roi_ax_decon.vlines(10*TR, y_lim[0], y_lim[1], color = 'red')
            roi_ax_decon.set_title(roi)
            # plt.savefig(os.path.join(fig_dir, f'decon_for_AUC_sub-{sub}_ses-{ses}_thres-{thres}_2-10.png'), facecolor='white', transparent=False)
            
            if roi_i % 3 == 0:            
                roi_ax_decon.set_ylabel("% BOLD")
            
            if roi_i >= 6:
                roi_ax_decon.set_xlabel("time from stimulus onset [s]")

            # fig, ax = plt.subplots()
            # for i in range(len(trials)):
            #     ax.plot(tcs[tcs['event type'] == trials[i]].time[6:16], tcs[tcs['event type'] == trials[i]].value[6:16])
            # y_lim = ax.get_ylim()
            # ax.vlines(0, -1.8, y_lim[1])
            # ax.vlines(TR, -1.8, y_lim[1], color = 'red')
            # ax.vlines(9 * TR, -1.8, y_lim[1], color = 'red')
            # plt.show()

            # print(len(tcs))
            # print(tcs.shape)
            # print(tcs)

            dur_aucs = []
            isi_aucs = []
            # x for plotting

            for i in range(len(trials)):
                
                # first method: using norm, also counting negative values
                if auc_method == 'norm':
                    auc = np.linalg.norm(tcs[tcs['event type'] == trials[i]].value[6+1:10]) # 15
                elif auc_method == 'sum':                
                # second method: using sum, negative values count as negative
                    auc = tcs[tcs['event type'] == trials[i]].value[6+1:10].sum()
                # setting 0 to 0
                if i == 0:
                    auc = 0
                
                ## normalize then add to axes_norm[0] if dur and else axes_norm[1]
                if i <= 6:
                    dur_aucs.append(auc)


                    if i == 5:
                        isi_aucs.append(auc)
                else:
                    isi_aucs.append(auc)
            
            # fig, axes = plt.subplots(1,2, figsize = (16, 8))
            roi_ax_dur = axes_dur.flatten()[roi_i]
            roi_ax_isi = axes_isi.flatten()[roi_i]
            x = np.array([0, 2, 4, 8, 16, 32, 64]) / 120 * 1000

            roi_ax_dur.plot(x, dur_aucs, marker = 'o')
            roi_ax_isi.plot(x, isi_aucs, marker = 'o')

            dur_aucs_arr = np.array(dur_aucs)
            isi_aucs_arr = np.array(isi_aucs)

            dur_aucs_norm = (dur_aucs_arr-dur_aucs_arr.min())/(dur_aucs_arr.max()-dur_aucs_arr.min())
            isi_aucs_norm = (isi_aucs_arr-dur_aucs_arr.min())/(dur_aucs_arr.max()-dur_aucs_arr.min())
            print(f'roi {roi_i} dur norm {dur_aucs_norm}')
            print(f'roi {roi_i} isi norm {isi_aucs_norm}')
            
            # # save results
            # np.save(os.path.join(deriv_folder, 'aucs', f'sub-{sub}', f'sub-{sub}_aucs-dur_roi-{roi}_best-{n_best_voxels}_method-{auc_method}_scaling-none.npy'), dur_aucs_arr)
            
            # np.save(os.path.join(deriv_folder, 'aucs', f'sub-{sub}', f'sub-{sub}_aucs-isi_roi-{roi}_best-{n_best_voxels}_method-{auc_method}_scaling-none.npy'), isi_aucs_arr)
            
            # np.save(os.path.join(deriv_folder, 'aucs', f'sub-{sub}', f'sub-{sub}_aucs-dur_roi-{roi}_best-{n_best_voxels}_method-{auc_method}_scaling-norm.npy'), dur_aucs_norm)
            
            # np.save(os.path.join(deriv_folder, 'aucs', f'sub-{sub}', f'sub-{sub}_aucs-isi_roi-{roi}_best-{n_best_voxels}_method-{auc_method}_scaling-norm.npy'), isi_aucs_norm)
                    
                    
            axes_norm[0].plot(x, dur_aucs_norm, marker = 'o', label=roi, color = colorwheel[roi_i])
            axes_norm[1].plot(x[[0, -1]], isi_aucs_norm[[0, -1]], marker = 'o', label=None, color = colorwheel[roi_i])
            
            # axes[0].set_title('Duration conditions AUC')
            # axes[1].set_title('ISI conditions AUC')
            
            if scale_plot == 'together':
                ylim_dur = axes_dur.flatten()[0].get_ylim()
                ylim_isi = axes_dur.flatten()[0].get_ylim()
            else:
                ylim_dur = roi_ax_dur.get_ylim()
                ylim_isi = roi_ax_isi.get_ylim()

            ymax = max(ylim_dur[1], ylim_isi[1])
            roi_ax_dur.set_ylim(0, ymax)
            roi_ax_isi.set_ylim(0, ymax)
            
            roi_ax_dur.set_title(roi)
            roi_ax_isi.set_title(roi)

            if roi_i % 3 == 0:            

                roi_ax_dur.set_ylabel("area under curve [a.u.]")
                roi_ax_isi.set_ylabel("area under curve [a.u.]")
            
            if roi_i >= 6:            
                roi_ax_dur.set_xlabel("duration time [ms]")
                roi_ax_isi.set_xlabel("isi time [ms]")
            
            # plt.savefig(os.path.join(fig_dir, f'AUC_sub-{sub}_ses-{ses}_thres-{thres}_2-10.png'), facecolor='white', transparent=False)
            
            # plt.show()
            # plt.clf()

            # rf.plot_model_fit()
            # rf.plot_timecourses()
            # plt.show()
            # plt.clf()

            # plotting y vs yhat
            # for i in range(2):
            #     fig = rf.plot_model_fit(xlim = (226*1.6 * i, 226*1.6 * (i+1)))
            #     out_dir = fig_dir
                
                # plt.savefig(os.path.join(fig_dir, f'decon_model_fit-sub-{sub}_ses-{ses}_thres-{thres}_run-{i}_ridge.png'), facecolor='white', transparent=False)
            
            # plt.show()
            # plt.clf()

            # plot_side_by_side(rf, time_series, save = True, out_dir = fig_dir)
            # plt.show()
            # plt.clf()

            # # # plot results
            # plot_results(trial_epochs, rf, save = True, out_dir = fig_dir)
            # plt.show()
            # plt.clf()
    
    if rois != []:
        axes_norm[0].set_xlabel("duration time [ms]")
        axes_norm[0].set_ylabel("area under curve [a.u.]")
        axes_norm[1].set_xlabel("isi time [ms]")
        
        fig_dur.suptitle(f"DUR AUC across ROIs from 100 best localized vertices")
        fig_isi.suptitle(f"ISI AUC across ROIs from 100 best localized vertices")
        fig_decon.suptitle(f"Deconvolution across ROIs from 100 best localized vertices")
        fig_norm.suptitle(f"DUR and ISI AUC from 100 best localized vertices per ROIs")
        plt.tight_layout()

        fig_dur.set_tight_layout(True)
        fig_isi.set_tight_layout(True)
        fig_decon.set_tight_layout(True)
        fig_norm.set_tight_layout(True)
        fig_norm.legend(ncols = 2, bbox_to_anchor=(0.55, .9), loc='upper left')

        # plt.show()
        # fig_dur.savefig(os.path.join(deriv_folder, 'figures', f'sub-{sub}','ROI-wise', f'ROI-wise_best-{n_best_voxels}_dur_AUC_scaling-{scale_plot}_method-{auc_method}.png'))
        # fig_isi.savefig(os.path.join(deriv_folder, 'figures', f'sub-{sub}','ROI-wise', f'ROI-wise_best-{n_best_voxels}_isi_AUC_scaling-{scale_plot}_method-{auc_method}.png'))
        # fig_decon.savefig(os.path.join(deriv_folder, 'figures', f'sub-{sub}','ROI-wise', f'ROI-wise_best-{n_best_voxels}_deconv_scaling-{scale_plot}_method-{auc_method}.png'))
        # fig_norm.savefig(os.path.join(deriv_folder, 'figures', f'sub-{sub}','ROI-wise', f'ROI-wise_best-{n_best_voxels}_durisi_AUC_scaling-{scale_plot}_method-{auc_method}.png'))

    ### TODO implement CV
    # task = 'CTS'
    # thres = 11 # first time CV was done, the thres was 11 (not indicated in file name)
    # n_runs = 10

    # for thres in thresholds:
    #     # for n_runs, n_repeats in [(3, 3), (4, 3), (5, 2), (6, 2), (10,1)]:
    #     all_r2 = []
    #     all_n_runs = []
    #     all_repeats = []
    #     all_folds = []

    #     for n_runs, n_repeats in [(3, 15), (4, 15), (5, 10), (6, 10), (7, 5), (8, 5), (9,5), (10,1)]:
    #         print(f"n_runs {n_runs}")
            
    #         this_run_r2 = []

    #         files = os.listdir(os.path.join(deriv_folder, 'timeseries'))

    #         time_series_file = [file for file in files if fnmatch.fnmatch(file,f'sub-{sub}_ses-{ses}_timeseries-extracted_thres-{thres}*.npy')]
    #         time_series = np.load(os.path.join(deriv_folder, 'timeseries', time_series_file[0]))
    #         print(time_series.shape)

    #         for j in range(n_repeats):
    #             print(f"repeat {j}")
    #             # select n runs randomly
    #             random_indeces = np.random.choice(np.arange(time_series.shape[0]), n_runs, False)
    #             random_indeces.sort()

    #             random_runs = time_series[random_indeces] # indexing all runs with this
    #             random_dms = task_dms[task][random_indeces]

    #             # set up full model for this random set (simply for its design matrix later on)
    #             full_rf_model = setup_deconvolution(random_runs, random_dms, n_stabilization, n_regressors = 15, plot_dms = False)

    #             # set up LOOCV on them
    #             loo = LeaveOneOut()
    #             loo.get_n_splits(random_runs)
                
    #             for i, (train_idx, test_idx) in enumerate(loo.split(random_runs)):
    #                 print(f"Fold {i}")
    #                 print(f'Train: {train_idx}')
    #                 print(f'Test: {test_idx}')    
    #                 # set up model on training set
    #                 rf_fold = setup_deconvolution(random_runs[train_idx], random_dms[train_idx], n_stabilization, n_regressors = 15, plot_dms = False)
    #                 rf_fold.fit()
                    
    #                 # cut out left out design from full design matrix
    #                 cut_design = index_rf_design(test_idx[0], full_rf_model.X)

    #                 # predict left out run
    #                 # pred = rf_fold.predict_from_design_matrix(cut_design)
    #                 pred = cut_design.dot(rf_fold.betas)

    #                 # calculate r2 of that prediction
    #                 loo_r2 = calculate_r2(random_runs[test_idx, n_stabilization:, :].reshape(226, 1), pred)
                    
    #                 # keep track of left-out r2
    #                 print(loo_r2)
    #                 # this_run_r2.append(loo_r2[0])

    #                 all_r2.append(loo_r2[0])
    #                 all_n_runs.append(n_runs)
    #                 all_repeats.append(i)
    #                 all_folds.append(j)

                
    #             # all_r2[n_runs] = this_run_r2
        
    #     # process the created results
    #     # print(all_r2)
    #     all_r2_df = pd.DataFrame({"r2":all_r2, "n_runs":all_n_runs, "repeat":all_repeats, 'fold' : all_folds})
    #     # print(all_r2_df)
    #     # sns.boxplot(all_r2_df, x= 'n_runs', y='r2')

        # fig, ax = plt.subplots()

        # sns.swarmplot(all_r2_df, x= 'n_runs', y='r2', alpha = .5, ax = ax)
        # sns.pointplot(all_r2_df, x= 'n_runs', y='r2', errorbar=('ci', 95), color='red', ax = ax)
        # plt.ylim(-.2, .7)

        # plt.title(f"CV-$R^2$ for a given number of runs at thres {thres}")

        # out_dir = os.path.join(deriv_folder, 'r2_across_loocv', f'sub-{sub}')
        # os.makedirs(out_dir, exist_ok=True)

        # ## Saving
        # # if thres:
        # #     all_r2_df.to_csv(os.path.join(out_dir, f"results_r2_across_loocv_thres-{thres}.csv"))
        # #     plt.savefig(os.path.join(out_dir,f"results_r2_across_loocv_thres-{thres}.png"))
        
        # # else:
        # #     all_r2_df.to_csv(os.path.join(out_dir, "results_r2_across_loocv.csv"))
        # #     plt.savefig(os.path.join(out_dir,"results_r2_across_loocv.png"))
        
        # # plt.show()
        # plt.clf()



    # thresholds = [9, 11]
    # nruns = [3,4]
    # repeats_per_nruns = [2,2]
    # all_r2_df = calculate_cv_r2_across_thresholds(sub, ses, thresholds, nruns, repeats_per_nruns)
    # print(all_r2_df)
