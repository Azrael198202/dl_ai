# dl
## 1.training 
```bash
# 1) create project and install requirements
pip install -r requirements.txt

# 2) training（auto download CIFAR-10）
python train.py

# 3) eval best
python eval.py

# 4) predict（image's path）
python predict.py your_image.png

```

## 2.app api
### run
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Docker CPU
```bash
docker compose -f docker-compose.cpu.yml up --build
```
Docker GPU（method A：compose）
```bash
docker compose -f docker-compose.gpu.yml up --build
```
Docker GPU（method B：command）
```bash
docker build -t ai-infer .
docker run --rm -p 8000:8000 --gpus all ai-infer
```

### Batch Image API Call Example
curl（multi files）
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "files=@img1.jpg" \
  -F "files=@img2.jpg" \
  -F "files=@img3.png"
```

result
```json
{
  "device": "cuda",
  "count": 3,
  "items": [
    {"index":0,"filename":"img1.jpg","pred_class":"cat","confidence":0.91},
    {"index":1,"filename":"img2.jpg","pred_class":"dog","confidence":0.88},
    {"index":2,"filename":"img3.png","pred_class":"truck","confidence":0.77}
  ]
}
```
