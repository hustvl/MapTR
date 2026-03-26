# 引入基礎設定檔，通常包含資料集路徑和預設的執行環境設定
_base_ = [
    '../datasets/custom_nus-3d.py',
    '../_base_/default_runtime.py'
]
# 啟用自定義的插件，這裡指向 MapTR 特有的模型和工具模組目錄
#
plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'

# 點雲/感知範圍 (Point Cloud Range): [x_min, y_min, z_min, x_max, y_max, z_max]
# 這裡定義了模型在 3D 空間中感知的邊界，x 軸從 -15 到 15，y 軸從 -30 到 30。
# If point cloud range is changed, the models should also change their point
# cloud range accordingly
# point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
point_cloud_range = [-15.0, -30.0,-10.0, 15.0, 30.0, 10.0]
voxel_size = [0.15, 0.15, 20.0] # 體素大小 (Voxel Size): 定義 3D 空間網格的解析度
dbound=[1.0, 35.0, 0.5] # 深度範圍設定: [起點, 終點, 步長]，用於 2D 到 3D 的深度估計 (LSS)

# 網格配置: 用於特徵轉換時的深度網格設定，這裡主要依賴 'depth'
grid_config = {
    'x': [-30.0, -30.0, 0.15], # useless
    'y': [-15.0, -15.0, 0.15], # useless
    'z': [-10, 10, 20],        # useless
    'depth': [1.0, 35.0, 0.5], # useful
}

# 圖像正規化參數 (使用 ImageNet 預設的均值和標準差)
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# nuScenes 資料集的一般 10 類動態物體 (車輛、行人等)
# For nuScenes we usually do 10-class detection
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

# ★ MapTR 核心關注的地圖類別：分隔線 (divider)、行人穿越道 (ped_crossing)、道路邊界 (boundary)
# map has classes: divider, ped_crossing, boundary
map_classes = ['divider', 'ped_crossing','boundary']
# fixed_ptsnum_per_line = 20
# map_classes = ['divider',]
# 向量化地圖的超參數設定
num_vec=50   # 預測的線段(向量)總數
fixed_ptsnum_per_gt_line = 20 # now only support fixed_pts > 0 # Ground Truth 中每條線固定的點數量
fixed_ptsnum_per_pred_line = 20 # 模型預測出每條線固定的點數量
eval_use_same_gt_sample_num_flag=True
num_map_classes = len(map_classes)

# 輸入模態設定：這裡只使用相機影像 (use_camera=True)，不使用光達 (LiDAR) 或雷達
input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)

# 模型特徵維度與 BEV (鳥瞰圖) 大小設定
_dim_ = 256          # 特徵通道數
_pos_dim_ = _dim_//2 # 位置編碼維度
_ffn_dim_ = _dim_*2  # 前饋神經網路維度
_num_levels_ = 1     # FPN 輸出層數，這裡只使用一層特徵圖輸出
# bev_h_ = 50
# bev_w_ = 50
bev_h_ = 200         # BEV 圖像的高度 (像素)
bev_w_ = 100         # BEV 圖像的寬度 (像素)
queue_length = 1 # each sequence contains `queue_length` frames. # 時序序列長度 (1表示單幀，無時序特徵融合)

# 輔助分割任務設定 (透過分割任務來增強前期的特徵提取能力)
aux_seg_cfg = dict(
    use_aux_seg=True,
    bev_seg=True,     # BEV 視角下的分割
    pv_seg=True,      # 透視視角 (Perspective View，即相機原圖) 的分割
    seg_classes=1,
    feat_down_sample=32,
    pv_thickness=1,
)

# =========================================================
# 模型架構定義 (Model Architecture)
# =========================================================
model = dict(
    type='MapTRv2',
    use_grid_mask=True,  # 在訓練過程中隨機遮擋部分圖像區域以增強模型的魯棒性
    video_test_mode=False,
    pretrained=dict(img='ckpts/resnet50-19c8e357.pth'),  # 預訓練權重
    # 圖像特徵提取骨幹網路設定 (ResNet-50)，輸出最後一層特徵圖 (out_indices=(3,))，並凍結前面幾層以保留預訓練的特徵
    img_backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(3,),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=False),
        norm_eval=True,
        style='pytorch'),
    # 2. 頸部網路 (Neck)：使用 FPN (特徵金字塔) 統整特徵維度為 256
    img_neck=dict(
        type='FPN',
        in_channels=[2048],
        out_channels=_dim_,
        start_level=0,
        add_extra_convs='on_output',
        num_outs=_num_levels_,
        relu_before_extra_convs=True),
    # 3. 預測頭 (Head)：MapTRv2 的核心，負責預測地圖點和線
    pts_bbox_head=dict(
        type='MapTRv2Head',
        bev_h=bev_h_,
        bev_w=bev_w_,
        num_query=900,        # Transformer Query 的數量
        num_vec_one2one=50,   # 一對一匹配的向量數量
        num_vec_one2many=300, # 一對多匹配的向量數量
        k_one2many=6,
        num_pts_per_vec=fixed_ptsnum_per_pred_line, # one bbox # 一條線幾個點 (20點)
        num_pts_per_gt_vec=fixed_ptsnum_per_gt_line,
        dir_interval=1,
        query_embed_type='instance_pts',  # 實例點的 Query 嵌入方式
        transform_method='minmax',
        gt_shift_pts_pattern='v2',
        num_classes=num_map_classes,
        in_channels=_dim_,
        sync_cls_avg_factor=True,
        with_box_refine=True,
        as_two_stage=False,
        code_size=2,  # 預測 x, y 兩個座標
        code_weights=[1.0, 1.0, 1.0, 1.0],
        aux_seg=aux_seg_cfg, # 引入前面的輔助分割
        # z_cfg=z_cfg,
        # 4. Transformer 設定：處理 2D 到 3D BEV 的轉換以及 Query 交互
        transformer=dict(
            type='MapTRPerceptionTransformer',
            rotate_prev_bev=True,
            use_shift=True,
            use_can_bus=True,
            embed_dims=_dim_,
            # Transformer 編碼器設定：LSSTransform，專為 BEV 轉換設計，包含深度估計和特徵下採樣
            encoder=dict(
                type='LSSTransform',
                in_channels=_dim_,
                out_channels=_dim_,
                feat_down_sample=32,
                pc_range=point_cloud_range,
                voxel_size=voxel_size,
                dbound=dbound,
                downsample=2,
                loss_depth_weight=3.0, # 深度估計損失權重
                depthnet_cfg=dict(use_dcn=False, with_cp=False, aspp_mid_channels=96),
                grid_config=grid_config,),
            # Transformer 解碼器設定：使用 Decoupled DETR 的解碼器層，包含自注意力、交叉注意力和前饋神經網路
            decoder=dict(
                type='MapTRDecoder',
                num_layers=6, # 解碼器層數
                return_intermediate=True,
                transformerlayers=dict(
                    type='DecoupledDetrTransformerDecoderLayer',
                    num_vec=num_vec,
                    num_pts_per_vec=fixed_ptsnum_per_pred_line,
                    # 注意力機制設定：包含兩層多頭自注意力和一層可變形交叉注意力
                    # Attention 機制：Self-Attention 交互 Query，Cross-Attention 抓取 BEV 特徵
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=_dim_,
                            num_heads=8,
                            dropout=0.1),
                        dict(
                            type='MultiheadAttention',
                            embed_dims=_dim_,
                            num_heads=8,
                            dropout=0.1),
                         dict(
                            type='CustomMSDeformableAttention',
                            embed_dims=_dim_,
                            num_levels=1),
                    ],

                    feedforward_channels=_ffn_dim_,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'self_attn', 'norm','cross_attn', 'norm',
                                     'ffn', 'norm')))),
        # Bbox 編碼與位置編碼設定
        bbox_coder=dict(
            type='MapTRNMSFreeCoder', # 這裡使用 NMS-Free 的編碼器，直接預測線段點的座標，而不是傳統的邊界框參數
            # post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            post_center_range=[-20, -35, -20, -35, 20, 35, 20, 35],
            pc_range=point_cloud_range,
            max_num=50,
            voxel_size=voxel_size,
            num_classes=num_map_classes),
        positional_encoding=dict(
            type='LearnedPositionalEncoding',
            num_feats=_pos_dim_,
            row_num_embed=bev_h_,
            col_num_embed=bev_w_,
            ),
        # 損失函數設定：分類使用 Focal Loss，回歸使用 L1 Loss 和 GIoU Loss，點位損失使用 PtsL1Loss，方向損失使用 PtsDirCosLoss，分割損失使用 SimpleLoss
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=0.0),
        loss_iou=dict(type='GIoULoss', loss_weight=0.0),
        loss_pts=dict(type='PtsL1Loss', 
                      loss_weight=5.0),
        loss_dir=dict(type='PtsDirCosLoss', loss_weight=0.005),
        loss_seg=dict(type='SimpleLoss', 
            pos_weight=4.0,
            loss_weight=1.0),
        loss_pv_seg=dict(type='SimpleLoss', 
                    pos_weight=1.0,
                    loss_weight=2.0),),
    # 4. 訓練與測試設定：定義訓練過程中的分配器 (Assigner)，用於將預測與 Ground Truth 進行匹配，並計算損失
    # model training and testing settings
    train_cfg=dict(pts=dict(
        grid_size=[512, 512, 1],
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        out_size_factor=4,
        assigner=dict(
            type='MapTRAssigner',
            cls_cost=dict(type='FocalLossCost', weight=2.0), # 分類成本，使用 Focal Loss 的成本計算方式，權重為 2.0
            reg_cost=dict(type='BBoxL1Cost', weight=0.0, box_format='xywh'), # 回歸成本，使用 L1 損失計算預測框與真實框之間的距離，權重為 0.0 (不直接使用邊界框回歸損失)，box_format='xywh' 表示使用中心點座標和寬高來計算損失
            # reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
            # iou_cost=dict(type='IoUCost', weight=1.0), # Fake cost. This is just to make it compatible with DETR head.
            iou_cost=dict(type='IoUCost', iou_mode='giou', weight=0.0), # IoU 成本，使用 GIoU 計算預測框與真實框之間的重疊程度，權重為 0.0 (不直接使用 IoU 損失)
            pts_cost=dict(type='OrderedPtsL1Cost', 
                      weight=5),# 點位成本，使用 L1 損失計算預測線段點與真實線段點之間的距離，並考慮點的順序，權重為 5
            pc_range=point_cloud_range))))

# =========================================================
# 資料處理流 (Data Pipeline) 與 資料集設定
# =========================================================
dataset_type = 'CustomNuScenesOfflineLocalMapDataset'
data_root = 'data/nuscenes/'
file_client_args = dict(backend='disk')

# 訓練時的資料增強與載入流程
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True), # 從文件載入多視角圖像，並轉換為 float32 類型
    dict(type='RandomScaleImageMultiViewImage', scales=[0.5]), # 隨機縮放圖像，這裡設定為 0.5 倍，增強模型對不同尺度的魯棒性
    dict(type='PhotoMetricDistortionMultiViewImage'),          # 隨機改變圖像的亮度、對比度、飽和度和色相，增強模型對光照變化的適應能力
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),      # 使用前面定義的 img_norm_cfg 進行圖像正規化，將像素值轉換為標準化的形式
    dict(                                                      # 從文件載入點雲數據，這裡指定了坐標類型為 LIDAR，並且載入 5 維的點雲數據 (x, y, z, intensity, ring)
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args),                  
    dict(type='CustomPointToMultiViewDepth', downsample=1, grid_config=grid_config), # 將點雲數據轉換為多視角的深度圖，這是 LSS (Lift-Splat-Shoot) 方法中的關鍵步驟，將 3D 點雲投影到 2D 圖像平面上，並生成深度圖 # 生成真實深度圖 (GT Depth)
    dict(type='PadMultiViewImageDepth', size_divisor=32),  # 將圖像和深度圖填充到尺寸為 32 的倍數，以適應後續的卷積操作
    dict(type='DefaultFormatBundle3D', with_gt=False, with_label=False,class_names=map_classes), # 將數據打包成模型需要的格式，這裡不包含 Ground Truth 和標籤，並且指定了地圖類別
    dict(type='CustomCollect3D', keys=['img', 'gt_depth']) # 定義了最終收集的數據鍵，這裡包括圖像和 Ground Truth 深度圖，這些將被送入模型進行訓練
]
# 測試/驗證時的資料處理流程 (無資料增強、無深度 GT)
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='RandomScaleImageMultiViewImage', scales=[0.5]),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
   
    dict(
        type='MultiScaleFlipAug3D', # 多尺度翻轉增強，這裡設定了圖像縮放為 0.5 倍，並且不進行翻轉 (flip=False)，主要用於測試時的多尺度評估
        img_scale=(1600, 900),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='PadMultiViewImage', size_divisor=32),
            dict(
                type='DefaultFormatBundle3D',         # 將數據打包成模型需要的格式，這裡不包含 Ground Truth 和標籤，並且指定了地圖類別
                with_gt=False, 
                with_label=False,
                class_names=map_classes),
            dict(type='CustomCollect3D', keys=['img']) # 測試時只收集圖像數據，送入模型進行預測，Ground Truth 不參與測試過程
        ])
]

# DataLoader 參數
data = dict(
    # batch_size=4, # 整體批次大小，這裡設定為 4，根據 GPU 的記憶體容量和模型大小進行調整
    samples_per_gpu=4, # 每個 GPU 的批次大小，這裡設定為 4，根據 GPU 的記憶體容量和模型大小進行調整
    workers_per_gpu=4, # 每個 GPU 的數據加載工作線程數，這裡設定為 4，可以根據 CPU 的性能和 I/O 能力進行調整
    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'nuscenes_map_infos_temporal_train.pkl',
        pipeline=train_pipeline,
        classes=class_names,
        modality=input_modality,
        aux_seg=aux_seg_cfg,
        test_mode=False,
        use_valid_flag=True,
        bev_size=(bev_h_, bev_w_),
        pc_range=point_cloud_range,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes,
        queue_length=queue_length,
        # we use box_type_3d='LiDAR' in kitti and nuscenes dataset
        # and box_type_3d='Depth' in sunrgbd and scannet dataset.
        box_type_3d='LiDAR'),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'nuscenes_map_infos_temporal_val.pkl',
        map_ann_file=data_root + 'nuscenes_map_anns_val.json',
        pipeline=test_pipeline,  bev_size=(bev_h_, bev_w_),
        pc_range=point_cloud_range,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes,
        classes=class_names, modality=input_modality, samples_per_gpu=1),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'nuscenes_map_infos_temporal_val.pkl',
        map_ann_file=data_root + 'nuscenes_map_anns_val.json',
        pipeline=test_pipeline, 
        bev_size=(bev_h_, bev_w_),
        pc_range=point_cloud_range,
        fixed_ptsnum_per_line=fixed_ptsnum_per_gt_line,
        eval_use_same_gt_sample_num_flag=eval_use_same_gt_sample_num_flag,
        padding_value=-10000,
        map_classes=map_classes,
        classes=class_names, 
        modality=input_modality),
    shuffler_sampler=dict(type='DistributedGroupSampler'),
    nonshuffler_sampler=dict(type='DistributedSampler')
)

optimizer = dict(
    type='AdamW',
    # lr=6e-4,
    lr=7.5e-5,
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.1),
        }),
    weight_decay=0.01)

optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
# learning policy
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3)
total_epochs = 24
evaluation = dict(interval=2, pipeline=test_pipeline, metric='chamfer',
                  save_best='NuscMap_chamfer/mAP', rule='greater')
# total_epochs = 50
# evaluation = dict(interval=1, pipeline=test_pipeline)

runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)

log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')
    ])
# fp16 = dict(loss_scale=512.)
fp16 = dict(loss_scale='dynamic') # dynamic 會自動監控梯度的數值，一旦發現快要溢位（Gradient Explosion），它會立刻自動調降 scale 來保護權重
checkpoint_config = dict(max_keep_ckpts=1, interval=2)
find_unused_parameters=True