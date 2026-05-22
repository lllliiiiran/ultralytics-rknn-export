from ultralytics import YOLO
import os

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    #model = YOLO(r"ultralytics\cfg\models\11\yolo11n-obb.yaml")
    model = YOLO(r"F:\ultralytics_yolo11-main-new\runs\obb\train36\weights\best.pt")
    # model = YOLO(r"C:\Users\Administrator\Desktop\fsdownload\runs\obb\train40\weights\best.pt")
    # model = YOLO(r'C:\Users\Administrator\Desktop\fsdownload\runs\obb\train11\weights\best.pt')
    # model.train(
    #     data=r'e:\obb_datasets_4_17\baby_pose_obb2.yaml',
    #     imgsz=640,
    #     epochs=250,
    #     batch=32,
    #     workers=6,
    #     device='0',
    #     classes=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22],
    #     weight_decay=0.0005,
    #     close_mosaic=50,
    #     hsv_h=0.015,
    #     hsv_s=0.5,
    #     hsv_v=0.3,
    #     degrees=20.0,
    #     translate=0.1,
    #     shear=5.0,
    #     scale=0.2,
    #     perspective=0.0005,
    #     flipud=0.0,
    #     fliplr=0.5,
    #     mixup=0.0,
    #     save_period=50,
    #     patience=50,
    #     priority_class_ids=[0,1,2,3,4,5,6,7,8],
    #     priority_weight=3.0,
    #     box=10.0,
    #     cls=0.5,
    #     dfl=1.5
    # )
    model.train(
        data=r'e:\all_datasets - 5 - 8\baby_pose_obb2.yaml',
        imgsz=640,
        epochs=250,
        batch=16,
        workers=4,
        device='0',
        #classes=[0,1,2,3,4,5,6,7,8,9,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25],
        classes=[0,1,2,3,4,5,6,7,8,9,11,12,13,14,15,16,17,18,19,20,23,24,25],
        # classes=[0,1,2],
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=3,
        weight_decay=0.0005,
        close_mosaic=50,
        hsv_h=0.005,
        hsv_s=0.5,
        hsv_v=0.5,
        degrees=20.0,
        translate=0.1,
        shear=10.0,
        scale=0.5,
        perspective=0.0005,
        flipud=0.5,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.5,
        # erasing=0.5,
        save_period=50,
        patience=20,
        # Extra OBB loss weight for selected classes.
        # priority_loss_items can be any subset of ["box", "cls", "dfl"].
        # Set priority_weight=1.0 or priority_loss_items=[] to disable this feature.
        priority_class_ids=[0, 1, 2, 7, 8, 9],
        priority_weight=2.0,
        priority_loss_items=["cls"],
        # box=12.0,  # 框损失权重
        # cls=0.5,   # 分类损失权重
        # dfl=1.5 
        # optimizer='AdamW',
        
    )
    # model.train(data=r'E:\obb_datasets_4_2_1335\baby_face_obb.yaml',
    #             imgsz=640,
    #             epochs=250,
    #             batch=16,
    #             workers=4,
    #             device='0',
    #             classes = [0,1,2,3,4,5,7,8,9],
    #             #lr0=0.0001,
    #             #lrf=0.01,
    #             #warmup_epochs = 5,
    #             #weight_decay = 0.0001,

    #             #project = "",
    #             #name = "exp_fixed",

    #             close_mosaic = 10,
    #             hsv_h = 0.005,
    #             hsv_s=0.8,
    #             hsv_v = 0.8,
    #             degrees = 60.0,
    #             translate = 0.1,
    #             shear = 10.0,
    #             scale = 0.8,
    #             perspective = 0.0005,
    #             flipud = 0.5,
    #             fliplr = 0.5,
    #             mosaic = 1.0,
    #             mixup = 0.0,
    #             erasing = 0.3
    #             )

