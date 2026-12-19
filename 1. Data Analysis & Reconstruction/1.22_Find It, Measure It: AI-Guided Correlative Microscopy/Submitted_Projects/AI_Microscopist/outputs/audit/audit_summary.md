```
====================================================================================================
SAMPLE: brass   (FusionScope_Hackathon_Brass_Dataset_20261202)   files=94   skipped .fsexp=['data/Brass/native_experiment/Hackathon 5.0.fsexp', 'data/Brass/native_experiment/Hackathon 6.0.fsexp']
====================================================================================================

  [.]
    Challenge_Summary.md                                               0.00 MB  
    FusionScope_Hackathon_Starter.ipynb                                0.01 MB  
    README.md                                                          0.00 MB  

  [data/Brass/EDS]
    eds_Cu_element_map.json                                            0.02 MB  112 values; units=% (as reported by FusionScope frame layer)
      geom: origin=(508.6000967025757, -269.59997832775116)   size=40x40   rot=0  corr=False  region='EDS Region 1 Map - Fast'
    eds_Cu_element_map.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[5.498e-05, 7.057e-05]
    eds_Cu_map_on_sem_grid.json                                        0.00 MB  14 values; units=% as reported by source EDS frame layer
    eds_Cu_map_on_sem_grid.npy                                         4.00 MB  float32  (1000, 1000)       nan=0.0 range=[3.135e-05, 7.096e-05]
    eds_Cu_map_on_sem_grid.tif                                         4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[5.071e-05, 6.851e-05]
    eds_Zn_element_map.json                                            0.02 MB  112 values; units=% (as reported by FusionScope frame layer)
      geom: origin=(508.6000967025757, -269.59997832775116)   size=40x40   rot=0  corr=False  region='EDS Region 1 Map - Fast'
    eds_Zn_element_map.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[1.461e-05, 2.319e-05]
    eds_Zn_map_on_sem_grid.json                                        0.00 MB  14 values; units=% as reported by source EDS frame layer
    eds_Zn_map_on_sem_grid.npy                                         4.00 MB  float32  (1000, 1000)       nan=0.0 range=[8.177e-06, 2.769e-05]
    eds_Zn_map_on_sem_grid.tif                                         4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[1.433e-05, 2.283e-05]
    eds_cumulative_spectrum_counts.npy                                 0.02 MB  float64  (2048,)            nan=0.0 range=[0.0, 2509000.0]
    eds_point_spectrum_counts.json                                     0.00 MB  59 values; units=null
    eds_point_spectrum_counts.npy                                      0.03 MB  float64  (4096,)            nan=0.0 range=[0.0, 7493.0]
    eds_point_spectrum_energy_eV.npy                                   0.03 MB  float64  (4096,)            nan=0.0 range=[-4.062, 20470.0]
    eds_spectral_cube_counts.npy                                     132.71 MB  float64  (90, 90, 2048)    
    eds_spectral_cube_metadata.json                                    0.78 MB  588 values; units=null
      geom: origin=(508.6000967025757, -269.59997832775116)   size=40x40   rot=0  corr=False  region='EDS Region 1 Map - Fast'
    eds_spectral_energy_eV.npy                                         0.02 MB  float64  (2048,)            nan=0.0 range=[0.0, 20470.0]

  [data/Brass/SEM_BSD_AFM]
    afm_coordinate_overlap_mask.json                                   0.00 MB  34 values; units=binary mask (0=no overlap, 1=coordinate overlap)
      2 regions: AFM Region 1, BSD Region 1
    afm_coordinate_overlap_mask.npy                                    0.25 MB  uint8    (500, 500)         nan=0.0 range=[0.0, 1.0]
    afm_coordinate_overlap_mask.tif                                    0.25 MB  uint8    (500, 500)         nan=0.0    p1-p99=[0.0, 1.0]
    afm_height_retrace_acquired.json                                   0.07 MB  1280 values; units=um
      geom: origin=(504.99997568130493, -256.7999359369278)   size=24.012828826904297x24.080795288085938   rot=0  corr=False  region='AFM Region 1'
    afm_height_retrace_acquired.tif                                    1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[3.461, 4.012]
    afm_height_retrace_acquired_feature_aligned_to_sem.json            0.00 MB  12 values; units=inherited from original AFM channel; see source TIFF sidecar
    afm_height_retrace_acquired_feature_aligned_to_sem.npy             4.00 MB  float32  (1000, 1000)       nan=0.372 range=[3.346, 3.994]
    afm_height_retrace_acquired_feature_aligned_to_sem.tif             4.00 MB  float32  (1000, 1000)       nan=0.372  p1-p99=[3.46, 3.951]
    afm_height_retrace_processed.json                                  0.07 MB  1280 values; units=um
      geom: origin=(504.99997568130493, -256.7999359369278)   size=24.012828826904297x24.080795288085938   rot=0  corr=False  region='AFM Region 1'
    afm_height_retrace_processed.tif                                   1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.1929, 0.05153]
    afm_height_retrace_processed_feature_aligned_to_sem.json           0.00 MB  12 values; units=inherited from original AFM channel; see source TIFF sidecar
    afm_height_retrace_processed_feature_aligned_to_sem.npy            4.00 MB  float32  (1000, 1000)       nan=0.372 range=[-0.3575, 0.1313]
    afm_height_retrace_processed_feature_aligned_to_sem.tif            4.00 MB  float32  (1000, 1000)       nan=0.372  p1-p99=[-0.2099, 0.05266]
    afm_height_trace_acquired.json                                     0.07 MB  1280 values; units=um
      geom: origin=(504.99997568130493, -256.7999359369278)   size=24.012828826904297x24.080795288085938   rot=0  corr=False  region='AFM Region 1'
    afm_height_trace_acquired.tif                                      1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[3.453, 4.011]
    afm_height_trace_acquired_feature_aligned_to_sem.json              0.00 MB  12 values; units=inherited from original AFM channel; see source TIFF sidecar
    afm_height_trace_acquired_feature_aligned_to_sem.npy               4.00 MB  float32  (1000, 1000)       nan=0.372 range=[3.291, 3.983]
    afm_height_trace_acquired_feature_aligned_to_sem.tif               4.00 MB  float32  (1000, 1000)       nan=0.372  p1-p99=[3.451, 3.94]
    afm_height_trace_processed.json                                    0.07 MB  1280 values; units=um
      geom: origin=(504.99997568130493, -256.7999359369278)   size=24.012828826904297x24.080795288085938   rot=0  corr=False  region='AFM Region 1'
    afm_height_trace_processed.tif                                     1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.2155, 0.06047]
    afm_height_trace_processed_feature_aligned_to_sem.json             0.00 MB  12 values; units=inherited from original AFM channel; see source TIFF sidecar
    afm_height_trace_processed_feature_aligned_to_sem.npy              4.00 MB  float32  (1000, 1000)       nan=0.372 range=[-0.3939, 0.1258]
    afm_height_trace_processed_feature_aligned_to_sem.tif              4.00 MB  float32  (1000, 1000)       nan=0.372  p1-p99=[-0.2337, 0.06151]
    bsd_NE.json                                                        0.18 MB  3426 values; units=Instrument signal; physical units not encoded in the sour...
      geom: origin=(516.8656306266785, -266.4344115257263)   size=27.86882781982422x27.86882781982422   rot=0  corr=False  region='BSD Region 1'
    bsd_NE.tif                                                         4.00 MB  float32  (1000, 1000)       nan=0.0022 p1-p99=[0.6538, 0.7565]
    bsd_NW.json                                                        0.18 MB  3426 values; units=Instrument signal; physical units not encoded in the sour...
      geom: origin=(516.8656306266785, -266.4344115257263)   size=27.86882781982422x27.86882781982422   rot=0  corr=False  region='BSD Region 1'
    bsd_NW.tif                                                         4.00 MB  float32  (1000, 1000)       nan=0.0022 p1-p99=[0.6505, 0.7449]
    bsd_SE.json                                                        0.18 MB  3426 values; units=Instrument signal; physical units not encoded in the sour...
      geom: origin=(516.8656306266785, -266.4344115257263)   size=27.86882781982422x27.86882781982422   rot=0  corr=False  region='BSD Region 1'
    bsd_SE.tif                                                         4.00 MB  float32  (1000, 1000)       nan=0.0022 p1-p99=[0.6547, 0.7624]
    bsd_SW.json                                                        0.18 MB  3426 values; units=Instrument signal; physical units not encoded in the sour...
      geom: origin=(516.8656306266785, -266.4344115257263)   size=27.86882781982422x27.86882781982422   rot=0  corr=False  region='BSD Region 1'
    bsd_SW.tif                                                         4.00 MB  float32  (1000, 1000)       nan=0.0022 p1-p99=[0.6292, 0.7485]
    bsd_coordinate_overlap_mask.json                                   0.00 MB  34 values; units=binary mask (0=no overlap, 1=coordinate overlap)
      2 regions: AFM Region 1, BSD Region 1
    bsd_coordinate_overlap_mask.npy                                    1.00 MB  uint8    (1000, 1000)       nan=0.0 range=[0.0, 1.0]
    bsd_coordinate_overlap_mask.tif                                    1.00 MB  uint8    (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    bsd_height_on_afm_coordinate_grid.json                             0.00 MB  6 values; units=um
    bsd_height_on_afm_coordinate_grid.npy                              1.00 MB  float32  (500, 500)         nan=0.6175 range=[0.3828, 0.5815]
    composition_processed.json                                         0.18 MB  3426 values; units=Instrument signal; physical units not encoded in the sour...
      geom: origin=(516.8656306266785, -266.4344115257263)   size=27.86882781982422x27.86882781982422   rot=0  corr=False  region='BSD Region 1'
    composition_processed.tif                                          4.00 MB  float32  (1000, 1000)       nan=0.0022 p1-p99=[0.6579, 0.7378]
    composition_raw.json                                               0.18 MB  3425 values; units=Instrument signal; physical units not encoded in the sour...
      geom: origin=(516.8656306266785, -266.4344115257263)   size=27.86882781982422x27.86882781982422   rot=0  corr=False  region='BSD Region 1'
    composition_raw.tif                                                4.00 MB  float32  (1000, 1000)       nan=1.0    p1-p99=None
    experiment_info.json                                               0.00 MB  7 values; units=null
    height_shape_from_shading_processed.json                           0.18 MB  3426 values; units=um
      geom: origin=(516.8656306266785, -266.4344115257263)   size=27.86882781982422x27.86882781982422   rot=0  corr=False  region='BSD Region 1'
    height_shape_from_shading_processed.tif                            4.00 MB  float32  (1000, 1000)       nan=0.0022 p1-p99=[0.2754, 0.598]
    height_shape_from_shading_raw.json                                 0.18 MB  3425 values; units=um
      geom: origin=(516.8656306266785, -266.4344115257263)   size=27.86882781982422x27.86882781982422   rot=0  corr=False  region='BSD Region 1'
    height_shape_from_shading_raw.tif                                  4.00 MB  float32  (1000, 1000)       nan=1.0    p1-p99=None
    sem_secondary_electron.json                                        0.04 MB  624 values; units=Instrument signal; physical units not encoded in the sour...
      geom: origin=(516.8656306266785, -266.4344115257263)   size=27.86882781982422x27.86882781982422   rot=0  corr=False  region='SEM Region 1'
    sem_secondary_electron.tif                                         4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.1029, 0.1336]

  [data/Brass/metadata]
    EDS_overview_metadata.json                                         0.00 MB  29 values; units=null
    acquisition_metadata_EDS.json                                      0.00 MB  10 values; units=null
    acquisition_metadata_SE_BSD_AFM.json                               0.00 MB  10 values; units=null
    cross_modal_registration.json                                      0.00 MB  22 values; units=null
    registration_assessment.json                                       0.15 MB  2658 values; units=null
      geom: origin=(504.99997568130493, -256.7999359369278)   size=24.012828826904297x24.080795288085938   rot=0  corr=False  region='AFM Region 1'

  [data/Brass/native_experiment]
    README.md                                                          0.00 MB  

  [data/Brass/optional_survey/Survey]
    acquisition_metadata.json                                          0.00 MB  10 values; units=null
    sem_secondary_electron_survey.json                                 0.04 MB  620 values; units=a.u.
      geom: origin=(343.44232845306396, -502.95951533317566)   size=29.999999046325684x30   rot=0  corr=False  region='Area 1'
    sem_secondary_electron_survey.tif                                  4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.09943, 0.133]

  [data/Brass/previews]
    afm_feature_overlay.png                                            1.22 MB  image 920x958 RGB
    afm_retrace.png                                                    0.16 MB  image 820x552 RGB
    afm_trace.png                                                      0.15 MB  image 820x552 RGB
    bsd_NE.png                                                         0.92 MB  image 820x852 RGB
    bsd_NW.png                                                         0.96 MB  image 820x852 RGB
    bsd_SE.png                                                         0.90 MB  image 820x852 RGB
    bsd_SW.png                                                         0.87 MB  image 820x852 RGB
    composition.png                                                    0.78 MB  image 820x852 RGB
    coordinate_overlap_overlay.png                                     0.21 MB  image 820x852 RGB
    correlated_overlay_all_channels.png                                2.12 MB  image 1076x1598 RGB
    cu_feature_overlay.png                                             1.44 MB  image 920x958 RGB
    eds_Cu.png                                                         0.02 MB  image 380x402 RGB
    eds_Zn.png                                                         0.02 MB  image 380x402 RGB
    height_shape_from_shading.png                                      0.18 MB  image 820x852 RGB
    optional_survey.png                                                1.07 MB  image 820x852 RGB
    sem_se.png                                                         0.90 MB  image 820x852 RGB
    zn_feature_overlay.png                                             1.44 MB  image 920x958 RGB

  [metadata]
    package_qc.json                                                    0.00 MB  25 values; units=null

====================================================================================================
SAMPLE: polymer   (FusionScope_Hackathon_Polymer_Dataset_20261202)   files=122   skipped .fsexp=['data/Polymer/native_experiment/Hackathon 7.0.fsexp']
====================================================================================================

  [.]
    Challenge_Summary.md                                               0.00 MB  
    FusionScope_Hackathon_Starter.ipynb                                0.01 MB  
    README.md                                                          0.00 MB  

  [data/Polymer/broad_area/SEM_BSD_AFM]
    afm_topography_retrace.json                                        0.03 MB  652 values; units=µm
      geom: origin=(-704.8671650886536, 42.327984660863876)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 3 AFM'
    afm_topography_retrace.tif                                         1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.1325, 0.134]
    afm_topography_trace.json                                          0.03 MB  663 values; units=µm
      geom: origin=(-704.8671650886536, 42.327984660863876)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 3 AFM'
    afm_topography_trace.tif                                           1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.1386, 0.1431]
    broad_area_afm_nominal_overlap_mask.json                           0.00 MB  29 values; units=null
      2 regions: Region 3 SEM, Region 3 AFM
    broad_area_afm_nominal_overlap_mask.npy                            1.00 MB  uint8    (1000, 1000)       nan=0.0 range=[0.0, 1.0]
    broad_area_afm_nominal_overlap_mask.tif                            1.00 MB  uint8    (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    bsd_composition_broad.json                                         0.09 MB  1698 values; units=null
      geom: origin=(-715.1296720504761, 33.470300525426865)   size=34.05940246582031x34.05940246582031   rot=-2.193450927734375e-05  corr=False  region='Region 3 SEM'
    bsd_composition_broad.tif                                          4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.08374, 0.1428]
    bsd_height_broad.json                                              0.09 MB  1698 values; units=µm
      geom: origin=(-715.1296720504761, 33.470300525426865)   size=34.05940246582031x34.05940246582031   rot=-2.193450927734375e-05  corr=False  region='Region 3 SEM'
    bsd_height_broad.tif                                               4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.1184, 1.039]
    bsd_ne_broad.json                                                  0.09 MB  1698 values; units=null
      geom: origin=(-715.1296720504761, 33.470300525426865)   size=34.05940246582031x34.05940246582031   rot=-2.193450927734375e-05  corr=False  region='Region 3 SEM'
    bsd_ne_broad.tif                                                   4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.08061, 0.1449]
    bsd_nw_broad.json                                                  0.09 MB  1702 values; units=null
      geom: origin=(-715.1296720504761, 33.470300525426865)   size=34.05940246582031x34.05940246582031   rot=-2.193450927734375e-05  corr=False  region='Region 3 SEM'
    bsd_nw_broad.tif                                                   4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.08392, 0.1509]
    bsd_se_broad.json                                                  0.09 MB  1698 values; units=null
      geom: origin=(-715.1296720504761, 33.470300525426865)   size=34.05940246582031x34.05940246582031   rot=-2.193450927734375e-05  corr=False  region='Region 3 SEM'
    bsd_se_broad.tif                                                   4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.08637, 0.1502]
    bsd_sw_broad.json                                                  0.09 MB  1698 values; units=null
      geom: origin=(-715.1296720504761, 33.470300525426865)   size=34.05940246582031x34.05940246582031   rot=-2.193450927734375e-05  corr=False  region='Region 3 SEM'
    bsd_sw_broad.tif                                                   4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.07863, 0.1492]
    fire_adhesion_retrace.json                                         0.01 MB  142 values; units=nN
      geom: origin=(-704.8671650886536, 42.327984660863876)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 3 AFM'
    fire_adhesion_retrace.tif                                          1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[72.48, 171.9]
    fire_adhesion_trace.json                                           0.01 MB  142 values; units=nN
      geom: origin=(-704.8671650886536, 42.327984660863876)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 3 AFM'
    fire_adhesion_trace.tif                                            1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[71.4, 153.6]
    fire_stiffness_retrace.json                                        0.01 MB  142 values; units=nN/µm
      geom: origin=(-704.8671650886536, 42.327984660863876)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 3 AFM'
    fire_stiffness_retrace.tif                                         1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[31950.0, 96920.0]
    fire_stiffness_trace.json                                          0.01 MB  142 values; units=nN/µm
      geom: origin=(-704.8671650886536, 42.327984660863876)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 3 AFM'
    fire_stiffness_trace.tif                                           1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[31500.0, 90230.0]
    sem_se_broad.json                                                  0.02 MB  326 values; units=null
      geom: origin=(-715.1296720504761, 33.470300525426865)   size=34.05940246582031x34.05940246582031   rot=-2.193450927734375e-05  corr=False  region='Region 3 SEM'
    sem_se_broad.tif                                                   4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.1667, 0.4356]

  [data/Polymer/fine_area/EDS]
    eds_cumulative_spectrum_counts.json                                0.00 MB  28 values; units=stored counts per spectral bin
    eds_cumulative_spectrum_counts.npy                                 0.02 MB  float64  (2048,)            nan=0.0 range=[0.0, 8074000.0]
    eds_inputRate.npy                                                  0.06 MB  float64  (90, 90)           nan=0.0 range=[19760.0, 21870.0]
    eds_liveTime.npy                                                   0.06 MB  float64  (90, 90)           nan=0.0 range=[0.498, 0.4982]
    eds_outputRate.npy                                                 0.06 MB  float64  (90, 90)           nan=0.0 range=[18780.0, 20700.0]
    eds_realTime.npy                                                   0.06 MB  float64  (90, 90)           nan=0.0 range=[0.5, 0.5]
    eds_spectral_cube_counts.json                                      0.00 MB  42 values; units=stored counts per spectral bin
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    eds_spectral_cube_counts.npy                                     132.71 MB  float64  (90, 90, 2048)    
    eds_spectral_energy_eV.json                                        0.00 MB  28 values; units=eV
    eds_spectral_energy_eV.npy                                         0.02 MB  float64  (2048,)            nan=0.0 range=[0.0, 20470.0]
    element_map_Z07_N.json                                             0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z07_N.tif                                              0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[0.0, 6.462e-07]
    element_map_Z10_Ne.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z10_Ne.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[5.211e-08, 1.989e-07]
    element_map_Z12_Mg.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z12_Mg.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[1.572e-07, 2.987e-07]
    element_map_Z13_Al.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z13_Al.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[5.168e-05, 5.503e-05]
    element_map_Z14_Si.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z14_Si.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[1.057e-07, 2.667e-07]
    element_map_Z21_Sc.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z21_Sc.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[2.308e-07, 6.444e-07]
    element_map_Z26_Fe.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z26_Fe.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[4.196e-07, 1.455e-06]
    element_map_Z27_Co.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z27_Co.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[4.059e-07, 1.548e-06]
    element_map_Z28_Ni.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z28_Ni.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[4.595e-07, 1.483e-06]
    element_map_Z30_Zn.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z30_Zn.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[5.44e-07, 1.342e-06]
    element_map_Z45_Rh.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z45_Rh.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[8.478e-07, 1.529e-06]
    element_map_Z54_Xe.json                                            0.01 MB  117 values; units=%
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.09808349609375e-05  corr=False  region='Region 4 EDS Map'
    element_map_Z54_Xe.tif                                             0.03 MB  float32  (90, 90)           nan=0.0    p1-p99=[1.172e-06, 2.158e-06]

  [data/Polymer/fine_area/SEM_BSD_AFM]
    afm_nominal_overlap_mask.json                                      0.00 MB  29 values; units=null
      2 regions: Region 4 SEM, Region 4
    afm_nominal_overlap_mask.npy                                       1.00 MB  uint8    (1000, 1000)       nan=0.0 range=[0.0, 1.0]
    afm_nominal_overlap_mask.tif                                       1.00 MB  uint8    (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    afm_topography_retrace.json                                        0.03 MB  644 values; units=µm
      geom: origin=(-525.5999073982239, -69.80007630586624)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4'
    afm_topography_retrace.tif                                         1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[3.59, 4.133]
    afm_topography_retrace_processed.json                              0.03 MB  644 values; units=µm
      geom: origin=(-525.5999073982239, -69.80007630586624)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4'
    afm_topography_retrace_processed.tif                               1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.0455, 0.04932]
    afm_topography_trace.json                                          0.03 MB  655 values; units=µm
      geom: origin=(-525.5999073982239, -69.80007630586624)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4'
    afm_topography_trace.tif                                           1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[3.589, 4.13]
    afm_topography_trace_processed.json                                0.03 MB  655 values; units=µm
      geom: origin=(-525.5999073982239, -69.80007630586624)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4'
    afm_topography_trace_processed.tif                                 1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.03171, 0.05217]
    bsd_composition.json                                               0.08 MB  1703 values; units=null
      geom: origin=(-534.5999789237976, -78.90002474188805)   size=40x40   rot=-2.193450927734375e-05  corr=False  region='Region 4 BSD'
    bsd_composition.tif                                                4.00 MB  float32  (1000, 1000)       nan=0.0048 p1-p99=[0.1369, 0.1549]
    bsd_height_shape_from_shading.json                                 0.08 MB  1703 values; units=µm
      geom: origin=(-534.5999789237976, -78.90002474188805)   size=40x40   rot=-2.193450927734375e-05  corr=False  region='Region 4 BSD'
    bsd_height_shape_from_shading.tif                                  4.00 MB  float32  (1000, 1000)       nan=0.0048 p1-p99=[0.01783, 0.0775]
    bsd_ne.json                                                        0.08 MB  1703 values; units=null
      geom: origin=(-534.5999789237976, -78.90002474188805)   size=40x40   rot=-2.193450927734375e-05  corr=False  region='Region 4 BSD'
    bsd_ne.tif                                                         4.00 MB  float32  (1000, 1000)       nan=0.0048 p1-p99=[0.1315, 0.1539]
    bsd_nw.json                                                        0.08 MB  1707 values; units=null
      geom: origin=(-534.5999789237976, -78.90002474188805)   size=40x40   rot=-2.193450927734375e-05  corr=False  region='Region 4 BSD'
    bsd_nw.tif                                                         4.00 MB  float32  (1000, 1000)       nan=0.0048 p1-p99=[0.1376, 0.16]
    bsd_se.json                                                        0.08 MB  1703 values; units=null
      geom: origin=(-534.5999789237976, -78.90002474188805)   size=40x40   rot=-2.193450927734375e-05  corr=False  region='Region 4 BSD'
    bsd_se.tif                                                         4.00 MB  float32  (1000, 1000)       nan=0.0048 p1-p99=[0.1388, 0.161]
    bsd_sw.json                                                        0.08 MB  1703 values; units=null
      geom: origin=(-534.5999789237976, -78.90002474188805)   size=40x40   rot=-2.193450927734375e-05  corr=False  region='Region 4 BSD'
    bsd_sw.tif                                                         4.00 MB  float32  (1000, 1000)       nan=0.0048 p1-p99=[0.1318, 0.155]
    fire_adhesion_retrace.json                                         0.01 MB  141 values; units=nN
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_adhesion_retrace.tif                                          1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[116.9, 527.0]
    fire_adhesion_trace.json                                           0.01 MB  141 values; units=nN
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_adhesion_trace.tif                                            1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[116.1, 533.8]
    fire_error_retrace.json                                            0.03 MB  654 values; units=µm
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_error_retrace.tif                                             1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.007162, 0.006594]
    fire_error_trace.json                                              0.03 MB  654 values; units=µm
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_error_trace.tif                                               1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.006571, 0.00689]
    fire_nominal_overlap_mask.json                                     0.00 MB  29 values; units=null
      2 regions: Region 4 SEM, Region 4 FIRE
    fire_nominal_overlap_mask.npy                                      1.00 MB  uint8    (1000, 1000)       nan=0.0 range=[0.0, 1.0]
    fire_nominal_overlap_mask.tif                                      1.00 MB  uint8    (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    fire_stiffness_retrace.json                                        0.01 MB  142 values; units=nN/µm
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_stiffness_retrace.tif                                         1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[7314.0, 83360.0]
    fire_stiffness_trace.json                                          0.01 MB  142 values; units=nN/µm
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_stiffness_trace.tif                                           1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[6927.0, 81760.0]
    fire_topography_retrace.json                                       0.03 MB  652 values; units=µm
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_topography_retrace.tif                                        1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[4.729, 5.234]
    fire_topography_retrace_processed.json                             0.03 MB  652 values; units=µm
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_topography_retrace_processed.tif                              1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.03583, 0.08735]
    fire_topography_trace.json                                         0.03 MB  663 values; units=µm
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_topography_trace.tif                                          1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[4.728, 5.235]
    fire_topography_trace_processed.json                               0.03 MB  663 values; units=µm
      geom: origin=(-525.5999073982239, -69.78930029273033)   size=21.98882484436035x22.010419845581055   rot=-2.193450927734375e-05  corr=False  region='Region 4 FIRE'
    fire_topography_trace_processed.tif                                1.00 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.03338, 0.08799]
    sem_se_15kV.json                                                   0.02 MB  325 values; units=null
      geom: origin=(-534.5999789237976, -78.79998952150345)   size=40x40   rot=-2.193450927734375e-05  corr=False  region='Region 4 SEM 15KV'
    sem_se_15kV.tif                                                    4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.3369, 0.4573]
    sem_se_7p5kV.json                                                  0.02 MB  326 values; units=null
      geom: origin=(-534.5999789237976, -78.90002474188805)   size=40x40   rot=-2.193450927734375e-05  corr=False  region='Region 4 SEM'
    sem_se_7p5kV.tif                                                   4.00 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.2914, 0.4211]

  [data/Polymer/metadata]
    experiment_metadata.json                                           0.00 MB  12 values; units=null
    registration_and_limitations.json                                  0.01 MB  176 values; units=null
      8 regions: Region 4 SEM, Region 4 BSD, Region 4 SEM 15KV, Region 4 EDS Map, Region 4, Region 4 FIRE

  [data/Polymer/native_experiment]
    README.md                                                          0.00 MB  

  [data/Polymer/previews]
    polymer_broad_area_large_feature_comparison.png                    2.55 MB  image 2720x1530 RGBA
    polymer_fine_area_overview.png                                     3.86 MB  image 2400x1280 RGBA

  [metadata]
    package_qc.json                                                    0.00 MB  25 values; units=null

====================================================================================================
SAMPLE: wire   (Wire_Dataset)   files=42   skipped .fsexp=['data/Superconducting_Wire/native_experiment/SuperConductingWire10.fsexp', 'data/Superconducting_Wire/native_experiment/SuperconductingWire11.fsexp']
====================================================================================================

  [.]
    Challenge_Summary.md                                               0.00 MB  
    FusionScope_Hackathon_Starter.ipynb                                0.01 MB  
    README.md                                                          0.00 MB  

  [data/Superconducting_Wire/AFM_SEM_EDS]
    afm_phase_retrace_20um_500px.json                                  0.00 MB  22 values; units=rad
      geom: origin=(-10.568705505084736, -29.73061585447637) um  size=20x20 um  rot=0  corr=False  region='Auto-Saved Scan (2)'
    afm_phase_retrace_20um_500px.tif                                   0.81 MB  float32  (500, 500)         nan=0.0    p1-p99=[-2.888, -2.231]
    afm_topography_retrace_20um_500px.json                             0.00 MB  22 values; units=um
      geom: origin=(-10.568705505084736, -29.73061585447637) um  size=20x20 um  rot=0  corr=False  region='Auto-Saved Scan (2)'
    afm_topography_retrace_20um_500px.tif                              0.92 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.2488, 0.1576]
    afm_topography_retrace_60um_500px.json                             0.00 MB  22 values; units=um
      geom: origin=(-34.75765974074602, -66.80881318449974) um  size=60x60 um  rot=0  corr=True  region='Correlated AFM EDS 1'
    afm_topography_retrace_60um_500px.tif                              0.92 MB  float32  (500, 500)         nan=0.0    p1-p99=[-0.2641, 0.1851]
    eds_Al_700um_1000px.json                                           0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-272.758480489254, 441.5638656616211) um  size=700x674.4251708984375 um  rot=0  corr=False  region='EDS Wide'
    eds_Al_700um_1000px.tif                                            1.55 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 0.3109]
    eds_C_700um_1000px.json                                            0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-272.758480489254, 441.5638656616211) um  size=700x674.4251708984375 um  rot=0  corr=False  region='EDS Wide'
    eds_C_700um_1000px.tif                                             0.03 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 0.0]
    eds_Cu_60um_1000px.json                                            0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-34.75765974074602, -66.80881318449974) um  size=60x60 um  rot=0  corr=False  region='eds2'
    eds_Cu_60um_1000px.tif                                             1.48 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    eds_Cu_700um_1000px.json                                           0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-272.758480489254, 441.5638656616211) um  size=700x674.4251708984375 um  rot=0  corr=False  region='EDS Wide'
    eds_Cu_700um_1000px.tif                                            2.31 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    eds_N_700um_1000px.json                                            0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-272.758480489254, 441.5638656616211) um  size=700x674.4251708984375 um  rot=0  corr=False  region='EDS Wide'
    eds_N_700um_1000px.tif                                             0.01 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 0.0]
    eds_Nb_60um_1000px.json                                            0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-34.75765974074602, -66.80881318449974) um  size=60x60 um  rot=0  corr=False  region='eds2'
    eds_Nb_60um_1000px.tif                                             1.95 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    eds_Nb_700um_1000px.json                                           0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-272.758480489254, 441.5638656616211) um  size=700x674.4251708984375 um  rot=0  corr=False  region='EDS Wide'
    eds_Nb_700um_1000px.tif                                            1.31 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 0.9039]
    eds_O_700um_1000px.json                                            0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-272.758480489254, 441.5638656616211) um  size=700x674.4251708984375 um  rot=0  corr=False  region='EDS Wide'
    eds_O_700um_1000px.tif                                             1.27 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    eds_Si_700um_1000px.json                                           0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-272.758480489254, 441.5638656616211) um  size=700x674.4251708984375 um  rot=0  corr=False  region='EDS Wide'
    eds_Si_700um_1000px.tif                                            1.84 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    eds_Sn_60um_1000px.json                                            0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-34.75765974074602, -66.80881318449974) um  size=60x60 um  rot=0  corr=False  region='eds2'
    eds_Sn_60um_1000px.tif                                             1.18 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 1.0]
    eds_Sn_700um_1000px.json                                           0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-272.758480489254, 441.5638656616211) um  size=700x674.4251708984375 um  rot=0  corr=False  region='EDS Wide'
    eds_Sn_700um_1000px.tif                                            1.28 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 0.8491]
    eds_Ta_60um_1000px.json                                            0.00 MB  24 values; units=a.u. (stored EDS map intensity)
      geom: origin=(-34.75765974074602, -66.80881318449974) um  size=60x60 um  rot=0  corr=False  region='eds2'
    eds_Ta_60um_1000px.tif                                             0.25 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.0, 0.09026]
    se_60um_4000px.json                                                0.00 MB  22 values; units=a.u.
      geom: origin=(-34.75765974074602, -66.80881318449974) um  size=60x60 um  rot=0  corr=False  region='Auto-Saved Scan (2)'
    se_60um_4000px.tif                                                44.17 MB  float32  (4000, 4000)       nan=0.0    p1-p99=[0.1151, 0.2602]
    se_700um_1000px.json                                               0.00 MB  22 values; units=a.u.
      geom: origin=(-272.758480489254, 441.5638656616211) um  size=700x674.4251708984375 um  rot=0.0001087188720703125  corr=False  region='SEM Wide'
    se_700um_1000px.tif                                                2.69 MB  float32  (1000, 1000)       nan=0.0001 p1-p99=[0.0347, 0.4541]

  [data/Superconducting_Wire]
    README.md                                                          0.00 MB  

  [data/Superconducting_Wire/metadata]
    dataset_metadata.json                                              0.02 MB  405 values; units=null
      17 regions: Auto-Saved Scan (2), Auto-Saved Scan (2), Correlated AFM EDS 1, EDS Wide, EDS Wide, eds2

  [data/Superconducting_Wire/native_experiment]
    README.md                                                          0.00 MB  

  [data/Superconducting_Wire/previews]
    eds_cross_section_500um_overview.webp                              0.55 MB  image 1104x1065 RGB

  [metadata]
    package_qc.json                                                    0.00 MB  25 values; units=null

====================================================================================================
SAMPLE: wire_eds_supplement   (Wire_EDS_Supplement_20261215)   files=65   skipped .fsexp=['SuperconductingWire_2026_12_15.fsexp']
====================================================================================================

  [.]
    README.md                                                          0.00 MB  
    SHA256SUMS.txt                                                     0.01 MB  
    load_example.py                                                    0.00 MB  

  [point_spectrum]
    acquisition_arrays.npz                                             0.00 MB  frameNumber:uint32(1, 1); inputRate:float64(1, 1); liveTime:float64(1, 1); outputRate:float64(1, 1); realTime:float64(1, 1); timeStamp:int64(1, 1)
    energy_nominal_eV.npy                                              0.03 MB  int64    (4096,)            nan=0.0 range=[0.0, 20480.0]
    spectra.json                                                       0.00 MB  35 values; units=null
    spectra.npz                                                        0.01 MB  spectra:float64(1, 1, 4096)
    spectrum_preview.png                                               0.06 MB  image 1400x560 RGBA
    spectrum_sum_pixels.csv                                            0.20 MB  4096 rows, header=['nominal_energy_eV', 'sum_stored_pixel_values']

  [ring1_200um]
    acquisition_arrays.npz                                             0.54 MB  CumulativeSpectrum:float64(1024,); frameNumber:uint32(400, 400); inputRate:float64(400, 400); liveTime:float64(400, 400); outputRate:float64(400, 400); realTime:float64(400, 400); timeStamp:uint64(400, 400)
    energy_nominal_eV.npy                                              0.01 MB  float64  (1024,)            nan=0.0 range=[0.0, 20450.0]
    maps_preview.png                                                   1.67 MB  image 1560x1170 RGBA
    r01_sem_se.json                                                    0.00 MB  47 values; units=stored SE signal
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x200   rot=0  corr=False  region='Spectrum-01'
    r01_sem_se.tif                                                     2.24 MB  float32  (1000, 1000)       nan=0.0    p1-p99=[0.03932, 0.1008]
    r02_sem_se.json                                                    0.00 MB  46 values; units=stored SE signal
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x89   rot=7.62939453125e-05  corr=False  region='Spectrum-1 - Ring 1 - SE'
    r02_sem_se.tif                                                     0.16 MB  float32  (178, 400)         nan=0.0    p1-p99=[0.03722, 0.09816]
    r03_eds_Al.json                                                    0.00 MB  38 values; units=stored instrument intensity; not concentration
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x200   rot=7.62939453125e-05  corr=False  region='Spectrum-1 - Ring 1 - EDS'
    r03_eds_Al.tif                                                     0.31 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 1.001e-08]
    r03_eds_C.json                                                     0.00 MB  38 values; units=stored instrument intensity; not concentration
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x200   rot=7.62939453125e-05  corr=False  region='Spectrum-1 - Ring 1 - EDS'
    r03_eds_C.tif                                                      0.53 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 4.919e-07]
    r03_eds_Cu.json                                                    0.00 MB  38 values; units=stored instrument intensity; not concentration
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x200   rot=7.62939453125e-05  corr=False  region='Spectrum-1 - Ring 1 - EDS'
    r03_eds_Cu.tif                                                     0.57 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 5.3e-07]
    r03_eds_Nb.json                                                    0.00 MB  38 values; units=stored instrument intensity; not concentration
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x200   rot=7.62939453125e-05  corr=False  region='Spectrum-1 - Ring 1 - EDS'
    r03_eds_Nb.tif                                                     0.56 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 2.962e-07]
    r03_eds_O.json                                                     0.00 MB  38 values; units=stored instrument intensity; not concentration
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x200   rot=7.62939453125e-05  corr=False  region='Spectrum-1 - Ring 1 - EDS'
    r03_eds_O.tif                                                      0.17 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 1.022e-07]
    r03_eds_Si.json                                                    0.00 MB  38 values; units=stored instrument intensity; not concentration
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x200   rot=7.62939453125e-05  corr=False  region='Spectrum-1 - Ring 1 - EDS'
    r03_eds_Si.tif                                                     0.40 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 1.688e-08]
    r03_eds_Sn.json                                                    0.00 MB  38 values; units=stored instrument intensity; not concentration
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x200   rot=7.62939453125e-05  corr=False  region='Spectrum-1 - Ring 1 - EDS'
    r03_eds_Sn.tif                                                     0.58 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 1.465e-07]
    r03_eds_Ti.json                                                    0.00 MB  38 values; units=stored instrument intensity; not concentration
      geom: origin=(443.35159826278687, 736.3257346153259)   size=200x200   rot=7.62939453125e-05  corr=False  region='Spectrum-1 - Ring 1 - EDS'
    r03_eds_Ti.tif                                                     0.48 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 3.621e-08]
    spectra.json                                                       0.01 MB  78 values; units=null
    spectra.npz                                                       17.05 MB  spectra:float64(400, 400, 1024)
    spectrum_instrument_cumulative.csv                                 0.05 MB  1024 rows, header=['nominal_energy_eV', 'stored_cumulative_value']
    spectrum_preview.png                                               0.05 MB  image 1400x560 RGBA
    spectrum_sum_pixels.csv                                            0.05 MB  1024 rows, header=['nominal_energy_eV', 'sum_stored_pixel_values']

  [ring2_440um]
    acquisition_arrays.npz                                             0.81 MB  CumulativeSpectrum:float64(2048,); frameNumber:uint32(400, 400); inputRate:float64(400, 400); liveTime:float64(400, 400); outputRate:float64(400, 400); realTime:float64(400, 400); timeStamp:uint64(400, 400)
    energy_nominal_eV.npy                                              0.02 MB  float64  (2048,)            nan=0.0 range=[0.0, 20470.0]
    maps_preview.png                                                   1.42 MB  image 1560x1170 RGBA
    r04_sem_se.json                                                    0.00 MB  47 values; units=stored SE signal
      geom: origin=(-656.4793717861176, 2244.0432453155518)   size=440x440   rot=7.62939453125e-05  corr=False  region='EDS-02'
    r04_sem_se.tif                                                     9.00 MB  float32  (2000, 2000)       nan=0.0    p1-p99=[0.0258, 0.1006]
    r05_sem_se.json                                                    0.00 MB  47 values; units=stored SE signal
      geom: origin=(-662.3000514507294, 2246.6998386383057)   size=440x440   rot=7.62939453125e-05  corr=False  region='EDS-02-2'
    r05_sem_se.tif                                                     0.36 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.03131, 0.1003]
    r06_eds_C.json                                                     0.00 MB  39 values; units=stored instrument intensity; not concentration
      geom: origin=(-662.3000514507294, 2246.6998386383057)   size=440x440   rot=0.0001983642578125  corr=False  region='EDS-02-2'
    r06_eds_C.tif                                                      0.57 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 1.576e-06]
    r06_eds_Cu.json                                                    0.00 MB  39 values; units=stored instrument intensity; not concentration
      geom: origin=(-662.3000514507294, 2246.6998386383057)   size=440x440   rot=0.0001983642578125  corr=False  region='EDS-02-2'
    r06_eds_Cu.tif                                                     0.58 MB  float32  (400, 400)         nan=0.0    p1-p99=[1.57e-08, 2.62e-06]
    r06_eds_Nb.json                                                    0.00 MB  39 values; units=stored instrument intensity; not concentration
      geom: origin=(-662.3000514507294, 2246.6998386383057)   size=440x440   rot=0.0001983642578125  corr=False  region='EDS-02-2'
    r06_eds_Nb.tif                                                     0.58 MB  float32  (400, 400)         nan=0.0    p1-p99=[6.908e-09, 1.644e-06]
    r06_eds_O.json                                                     0.00 MB  39 values; units=stored instrument intensity; not concentration
      geom: origin=(-662.3000514507294, 2246.6998386383057)   size=440x440   rot=0.0001983642578125  corr=False  region='EDS-02-2'
    r06_eds_O.tif                                                      0.40 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 2.387e-07]
    r06_eds_Si.json                                                    0.00 MB  39 values; units=stored instrument intensity; not concentration
      geom: origin=(-662.3000514507294, 2246.6998386383057)   size=440x440   rot=0.0001983642578125  corr=False  region='EDS-02-2'
    r06_eds_Si.tif                                                     0.57 MB  float32  (400, 400)         nan=0.0    p1-p99=[0.0, 5.474e-08]
    r06_eds_Sn.json                                                    0.00 MB  39 values; units=stored instrument intensity; not concentration
      geom: origin=(-662.3000514507294, 2246.6998386383057)   size=440x440   rot=0.0001983642578125  corr=False  region='EDS-02-2'
    r06_eds_Sn.tif                                                     0.57 MB  float32  (400, 400)         nan=0.0    p1-p99=[2.06e-08, 5.799e-07]
    r07_sem_se.json                                                    0.00 MB  47 values; units=stored SE signal
      geom: origin=(-742.3000514507294, 2166.6998386383057)   size=600x600   rot=7.62939453125e-05  corr=False  region='EDS-02-3'
    r07_sem_se.tif                                                    10.02 MB  float32  (2000, 2000)       nan=0.0002 p1-p99=[0.02165, 0.5016]
    spectra.json                                                       0.01 MB  78 values; units=null
    spectra.npz                                                       56.49 MB  spectra:float64(400, 400, 2048)
    spectrum_instrument_cumulative.csv                                 0.10 MB  2048 rows, header=['nominal_energy_eV', 'stored_cumulative_value']
    spectrum_preview.png                                               0.06 MB  image 1400x560 RGBA
    spectrum_sum_pixels.csv                                            0.10 MB  2048 rows, header=['nominal_energy_eV', 'sum_stored_pixel_values']

  [survey]
    r00_sem_se.json                                                    0.00 MB  36 values; units=stored SE signal
    r00_sem_se.tif                                                     5.52 MB  float32  (2000, 2000)       nan=0.5103 p1-p99=[0.02431, 0.281]

====================================================================================================
GEOMETRY TABLE  (sidecar of each TIFF/NPY channel -> physical field, um)
====================================================================================================
  brass                data/Brass/EDS/eds_Cu_element_map.tif                      (90, 90)       x0=508.600096 y0=-269.59997 w=      40 h=      40     px=0.4444x0.4444 /px
  brass                data/Brass/EDS/eds_Zn_element_map.tif                      (90, 90)       x0=508.600096 y0=-269.59997 w=      40 h=      40     px=0.4444x0.4444 /px
  brass                data/Brass/SEM_BSD_AFM/afm_height_retrace_acquired.tif     (500, 500)     x0=504.999975 y0=-256.79993 w=24.01282 h=24.08079     px=0.0480x0.0482 /px
  brass                data/Brass/SEM_BSD_AFM/afm_height_retrace_processed.tif    (500, 500)     x0=504.999975 y0=-256.79993 w=24.01282 h=24.08079     px=0.0480x0.0482 /px
  brass                data/Brass/SEM_BSD_AFM/afm_height_trace_acquired.tif       (500, 500)     x0=504.999975 y0=-256.79993 w=24.01282 h=24.08079     px=0.0480x0.0482 /px
  brass                data/Brass/SEM_BSD_AFM/afm_height_trace_processed.tif      (500, 500)     x0=504.999975 y0=-256.79993 w=24.01282 h=24.08079     px=0.0480x0.0482 /px
  brass                data/Brass/SEM_BSD_AFM/bsd_NE.tif                          (1000, 1000)   x0=516.865630 y0=-266.43441 w=27.86882 h=27.86882     px=0.0279x0.0279 /px
  brass                data/Brass/SEM_BSD_AFM/bsd_NW.tif                          (1000, 1000)   x0=516.865630 y0=-266.43441 w=27.86882 h=27.86882     px=0.0279x0.0279 /px
  brass                data/Brass/SEM_BSD_AFM/bsd_SE.tif                          (1000, 1000)   x0=516.865630 y0=-266.43441 w=27.86882 h=27.86882     px=0.0279x0.0279 /px
  brass                data/Brass/SEM_BSD_AFM/bsd_SW.tif                          (1000, 1000)   x0=516.865630 y0=-266.43441 w=27.86882 h=27.86882     px=0.0279x0.0279 /px
  brass                data/Brass/SEM_BSD_AFM/composition_processed.tif           (1000, 1000)   x0=516.865630 y0=-266.43441 w=27.86882 h=27.86882     px=0.0279x0.0279 /px
  brass                data/Brass/SEM_BSD_AFM/composition_raw.tif                 (1000, 1000)   x0=516.865630 y0=-266.43441 w=27.86882 h=27.86882     px=0.0279x0.0279 /px
  brass                /Brass/SEM_BSD_AFM/height_shape_from_shading_processed.tif (1000, 1000)   x0=516.865630 y0=-266.43441 w=27.86882 h=27.86882     px=0.0279x0.0279 /px
  brass                data/Brass/SEM_BSD_AFM/height_shape_from_shading_raw.tif   (1000, 1000)   x0=516.865630 y0=-266.43441 w=27.86882 h=27.86882     px=0.0279x0.0279 /px
  brass                data/Brass/SEM_BSD_AFM/sem_secondary_electron.tif          (1000, 1000)   x0=516.865630 y0=-266.43441 w=27.86882 h=27.86882     px=0.0279x0.0279 /px
  brass                s/optional_survey/Survey/sem_secondary_electron_survey.tif (1000, 1000)   x0=343.442328 y0=-502.95951 w=29.99999 h=      30     px=0.0300x0.0300 /px
  polymer              /Polymer/broad_area/SEM_BSD_AFM/afm_topography_retrace.tif (500, 500)     x0=-704.86716 y0=42.3279846 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              ta/Polymer/broad_area/SEM_BSD_AFM/afm_topography_trace.tif (500, 500)     x0=-704.86716 y0=42.3279846 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              a/Polymer/broad_area/SEM_BSD_AFM/bsd_composition_broad.tif (1000, 1000)   x0=-715.12967 y0=33.4703005 w=34.05940 h=34.05940     px=0.0341x0.0341 /px
  polymer              data/Polymer/broad_area/SEM_BSD_AFM/bsd_height_broad.tif   (1000, 1000)   x0=-715.12967 y0=33.4703005 w=34.05940 h=34.05940     px=0.0341x0.0341 /px
  polymer              data/Polymer/broad_area/SEM_BSD_AFM/bsd_ne_broad.tif       (1000, 1000)   x0=-715.12967 y0=33.4703005 w=34.05940 h=34.05940     px=0.0341x0.0341 /px
  polymer              data/Polymer/broad_area/SEM_BSD_AFM/bsd_nw_broad.tif       (1000, 1000)   x0=-715.12967 y0=33.4703005 w=34.05940 h=34.05940     px=0.0341x0.0341 /px
  polymer              data/Polymer/broad_area/SEM_BSD_AFM/bsd_se_broad.tif       (1000, 1000)   x0=-715.12967 y0=33.4703005 w=34.05940 h=34.05940     px=0.0341x0.0341 /px
  polymer              data/Polymer/broad_area/SEM_BSD_AFM/bsd_sw_broad.tif       (1000, 1000)   x0=-715.12967 y0=33.4703005 w=34.05940 h=34.05940     px=0.0341x0.0341 /px
  polymer              a/Polymer/broad_area/SEM_BSD_AFM/fire_adhesion_retrace.tif (500, 500)     x0=-704.86716 y0=42.3279846 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              ata/Polymer/broad_area/SEM_BSD_AFM/fire_adhesion_trace.tif (500, 500)     x0=-704.86716 y0=42.3279846 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              /Polymer/broad_area/SEM_BSD_AFM/fire_stiffness_retrace.tif (500, 500)     x0=-704.86716 y0=42.3279846 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              ta/Polymer/broad_area/SEM_BSD_AFM/fire_stiffness_trace.tif (500, 500)     x0=-704.86716 y0=42.3279846 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              data/Polymer/broad_area/SEM_BSD_AFM/sem_se_broad.tif       (1000, 1000)   x0=-715.12967 y0=33.4703005 w=34.05940 h=34.05940     px=0.0341x0.0341 /px
  polymer              data/Polymer/fine_area/EDS/eds_spectral_cube_counts.npy    (90, 90, 2048) x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.0195x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z07_N.tif           (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z10_Ne.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z12_Mg.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z13_Al.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z14_Si.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z21_Sc.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z26_Fe.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z27_Co.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z28_Ni.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z30_Zn.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z45_Rh.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              data/Polymer/fine_area/EDS/element_map_Z54_Xe.tif          (90, 90)       x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.4444x0.4444 /px
  polymer              a/Polymer/fine_area/SEM_BSD_AFM/afm_topography_retrace.tif (500, 500)     x0=-525.59990 y0=-69.800076 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              fine_area/SEM_BSD_AFM/afm_topography_retrace_processed.tif (500, 500)     x0=-525.59990 y0=-69.800076 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              ata/Polymer/fine_area/SEM_BSD_AFM/afm_topography_trace.tif (500, 500)     x0=-525.59990 y0=-69.800076 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              r/fine_area/SEM_BSD_AFM/afm_topography_trace_processed.tif (500, 500)     x0=-525.59990 y0=-69.800076 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/bsd_composition.tif     (1000, 1000)   x0=-534.59997 y0=-78.900024 w=      40 h=      40     px=0.0400x0.0400 /px
  polymer              er/fine_area/SEM_BSD_AFM/bsd_height_shape_from_shading.tif (1000, 1000)   x0=-534.59997 y0=-78.900024 w=      40 h=      40     px=0.0400x0.0400 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/bsd_ne.tif              (1000, 1000)   x0=-534.59997 y0=-78.900024 w=      40 h=      40     px=0.0400x0.0400 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/bsd_nw.tif              (1000, 1000)   x0=-534.59997 y0=-78.900024 w=      40 h=      40     px=0.0400x0.0400 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/bsd_se.tif              (1000, 1000)   x0=-534.59997 y0=-78.900024 w=      40 h=      40     px=0.0400x0.0400 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/bsd_sw.tif              (1000, 1000)   x0=-534.59997 y0=-78.900024 w=      40 h=      40     px=0.0400x0.0400 /px
  polymer              ta/Polymer/fine_area/SEM_BSD_AFM/fire_adhesion_retrace.tif (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/fire_adhesion_trace.tif (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/fire_error_retrace.tif  (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/fire_error_trace.tif    (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              a/Polymer/fine_area/SEM_BSD_AFM/fire_stiffness_retrace.tif (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              ata/Polymer/fine_area/SEM_BSD_AFM/fire_stiffness_trace.tif (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              /Polymer/fine_area/SEM_BSD_AFM/fire_topography_retrace.tif (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              ine_area/SEM_BSD_AFM/fire_topography_retrace_processed.tif (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              ta/Polymer/fine_area/SEM_BSD_AFM/fire_topography_trace.tif (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              /fine_area/SEM_BSD_AFM/fire_topography_trace_processed.tif (500, 500)     x0=-525.59990 y0=-69.789300 w=21.98882 h=22.01041     px=0.0440x0.0440 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/sem_se_15kV.tif         (1000, 1000)   x0=-534.59997 y0=-78.799989 w=      40 h=      40     px=0.0400x0.0400 /px
  polymer              data/Polymer/fine_area/SEM_BSD_AFM/sem_se_7p5kV.tif        (1000, 1000)   x0=-534.59997 y0=-78.900024 w=      40 h=      40     px=0.0400x0.0400 /px
  wire                 nducting_Wire/AFM_SEM_EDS/afm_phase_retrace_20um_500px.tif (500, 500)     x0=-10.568705 y0=-29.730615 w=      20 h=      20 um  px=0.0400x0.0400 um/px
  wire                 ing_Wire/AFM_SEM_EDS/afm_topography_retrace_20um_500px.tif (500, 500)     x0=-10.568705 y0=-29.730615 w=      20 h=      20 um  px=0.0400x0.0400 um/px
  wire                 ing_Wire/AFM_SEM_EDS/afm_topography_retrace_60um_500px.tif (500, 500)     x0=-34.757659 y0=-66.808813 w=      60 h=      60 um  px=0.1200x0.1200 um/px
  wire                 a/Superconducting_Wire/AFM_SEM_EDS/eds_Al_700um_1000px.tif (1000, 1000)   x0=-272.75848 y0=441.563865 w=     700 h=674.4251 um  px=0.7000x0.6744 um/px
  wire                 ta/Superconducting_Wire/AFM_SEM_EDS/eds_C_700um_1000px.tif (1000, 1000)   x0=-272.75848 y0=441.563865 w=     700 h=674.4251 um  px=0.7000x0.6744 um/px
  wire                 ta/Superconducting_Wire/AFM_SEM_EDS/eds_Cu_60um_1000px.tif (1000, 1000)   x0=-34.757659 y0=-66.808813 w=      60 h=      60 um  px=0.0600x0.0600 um/px
  wire                 a/Superconducting_Wire/AFM_SEM_EDS/eds_Cu_700um_1000px.tif (1000, 1000)   x0=-272.75848 y0=441.563865 w=     700 h=674.4251 um  px=0.7000x0.6744 um/px
  wire                 ta/Superconducting_Wire/AFM_SEM_EDS/eds_N_700um_1000px.tif (1000, 1000)   x0=-272.75848 y0=441.563865 w=     700 h=674.4251 um  px=0.7000x0.6744 um/px
  wire                 ta/Superconducting_Wire/AFM_SEM_EDS/eds_Nb_60um_1000px.tif (1000, 1000)   x0=-34.757659 y0=-66.808813 w=      60 h=      60 um  px=0.0600x0.0600 um/px
  wire                 a/Superconducting_Wire/AFM_SEM_EDS/eds_Nb_700um_1000px.tif (1000, 1000)   x0=-272.75848 y0=441.563865 w=     700 h=674.4251 um  px=0.7000x0.6744 um/px
  wire                 ta/Superconducting_Wire/AFM_SEM_EDS/eds_O_700um_1000px.tif (1000, 1000)   x0=-272.75848 y0=441.563865 w=     700 h=674.4251 um  px=0.7000x0.6744 um/px
  wire                 a/Superconducting_Wire/AFM_SEM_EDS/eds_Si_700um_1000px.tif (1000, 1000)   x0=-272.75848 y0=441.563865 w=     700 h=674.4251 um  px=0.7000x0.6744 um/px
  wire                 ta/Superconducting_Wire/AFM_SEM_EDS/eds_Sn_60um_1000px.tif (1000, 1000)   x0=-34.757659 y0=-66.808813 w=      60 h=      60 um  px=0.0600x0.0600 um/px
  wire                 a/Superconducting_Wire/AFM_SEM_EDS/eds_Sn_700um_1000px.tif (1000, 1000)   x0=-272.75848 y0=441.563865 w=     700 h=674.4251 um  px=0.7000x0.6744 um/px
  wire                 ta/Superconducting_Wire/AFM_SEM_EDS/eds_Ta_60um_1000px.tif (1000, 1000)   x0=-34.757659 y0=-66.808813 w=      60 h=      60 um  px=0.0600x0.0600 um/px
  wire                 data/Superconducting_Wire/AFM_SEM_EDS/se_60um_4000px.tif   (4000, 4000)   x0=-34.757659 y0=-66.808813 w=      60 h=      60 um  px=0.0150x0.0150 um/px
  wire                 data/Superconducting_Wire/AFM_SEM_EDS/se_700um_1000px.tif  (1000, 1000)   x0=-272.75848 y0=441.563865 w=     700 h=674.4251 um  px=0.7000x0.6744 um/px
  wire_eds_supplement  ring1_200um/r01_sem_se.tif                                 (1000, 1000)   x0=443.351598 y0=736.325734 w=     200 h=     200     px=0.2000x0.2000 /px
  wire_eds_supplement  ring1_200um/r02_sem_se.tif                                 (178, 400)     x0=443.351598 y0=736.325734 w=     200 h=      89     px=0.5000x0.5000 /px
  wire_eds_supplement  ring1_200um/r03_eds_Al.tif                                 (400, 400)     x0=443.351598 y0=736.325734 w=     200 h=     200     px=0.5000x0.5000 /px
  wire_eds_supplement  ring1_200um/r03_eds_C.tif                                  (400, 400)     x0=443.351598 y0=736.325734 w=     200 h=     200     px=0.5000x0.5000 /px
  wire_eds_supplement  ring1_200um/r03_eds_Cu.tif                                 (400, 400)     x0=443.351598 y0=736.325734 w=     200 h=     200     px=0.5000x0.5000 /px
  wire_eds_supplement  ring1_200um/r03_eds_Nb.tif                                 (400, 400)     x0=443.351598 y0=736.325734 w=     200 h=     200     px=0.5000x0.5000 /px
  wire_eds_supplement  ring1_200um/r03_eds_O.tif                                  (400, 400)     x0=443.351598 y0=736.325734 w=     200 h=     200     px=0.5000x0.5000 /px
  wire_eds_supplement  ring1_200um/r03_eds_Si.tif                                 (400, 400)     x0=443.351598 y0=736.325734 w=     200 h=     200     px=0.5000x0.5000 /px
  wire_eds_supplement  ring1_200um/r03_eds_Sn.tif                                 (400, 400)     x0=443.351598 y0=736.325734 w=     200 h=     200     px=0.5000x0.5000 /px
  wire_eds_supplement  ring1_200um/r03_eds_Ti.tif                                 (400, 400)     x0=443.351598 y0=736.325734 w=     200 h=     200     px=0.5000x0.5000 /px
  wire_eds_supplement  ring2_440um/r04_sem_se.tif                                 (2000, 2000)   x0=-656.47937 y0=2244.04324 w=     440 h=     440     px=0.2200x0.2200 /px
  wire_eds_supplement  ring2_440um/r05_sem_se.tif                                 (400, 400)     x0=-662.30005 y0=2246.69983 w=     440 h=     440     px=1.1000x1.1000 /px
  wire_eds_supplement  ring2_440um/r06_eds_C.tif                                  (400, 400)     x0=-662.30005 y0=2246.69983 w=     440 h=     440     px=1.1000x1.1000 /px
  wire_eds_supplement  ring2_440um/r06_eds_Cu.tif                                 (400, 400)     x0=-662.30005 y0=2246.69983 w=     440 h=     440     px=1.1000x1.1000 /px
  wire_eds_supplement  ring2_440um/r06_eds_Nb.tif                                 (400, 400)     x0=-662.30005 y0=2246.69983 w=     440 h=     440     px=1.1000x1.1000 /px
  wire_eds_supplement  ring2_440um/r06_eds_O.tif                                  (400, 400)     x0=-662.30005 y0=2246.69983 w=     440 h=     440     px=1.1000x1.1000 /px
  wire_eds_supplement  ring2_440um/r06_eds_Si.tif                                 (400, 400)     x0=-662.30005 y0=2246.69983 w=     440 h=     440     px=1.1000x1.1000 /px
  wire_eds_supplement  ring2_440um/r06_eds_Sn.tif                                 (400, 400)     x0=-662.30005 y0=2246.69983 w=     440 h=     440     px=1.1000x1.1000 /px
  wire_eds_supplement  ring2_440um/r07_sem_se.tif                                 (2000, 2000)   x0=-742.30005 y0=2166.69983 w=     600 h=     600     px=0.3000x0.3000 /px
```
