from ultralytics import YOLO
import os

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    model = YOLO(r"ultralytics\cfg\models\11\yolo11n.yaml")
    #model = YOLO("yolo11n.pt")
    #model = YOLO(r'runs\detect\train2\weights\best.pt')

    model.train(data=r'D:\ultralytics_yolo11-main\mydata.yaml',
                imgsz=640,
                epochs=200,
                single_cls=False,  # 多类别设置False
                batch=8,
                lr0=0.0001,
                lrf=0.01,
                #project = "123",
                #name = "567"
                #optimizer="sGD",
                #pretrained=True,

                warmup_epochs = 5,
                close_mosaic = 15,
                weight_decay = 0.0001,
                #degrees = 15.0,
                workers=8,
                device='0'
                #plots = True,
                #save_period = 1
                )