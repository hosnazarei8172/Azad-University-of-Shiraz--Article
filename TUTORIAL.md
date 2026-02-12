# 📚 Step-by-Step Tutorial: From Zero to Paper

این راهنمای کامل برای اجرای پروژه از صفر تا داشتن نتایج برای مقاله

## 📅 Timeline کلی

| مرحله | زمان تخمینی | توضیحات |
|-------|-------------|---------|
| نصب و راه‌اندازی | 1-2 ساعت | یکبار برای همیشه |
| دانلود و آماده‌سازی دیتاست | 2-3 ساعت | دانلود + پردازش |
| آموزش مدل | 4-6 ساعت | روی GPU |
| ارزیابی و مقایسه | 30 دقیقه | خودکار |
| نوشتن مقاله | 1-2 هفته | شما! |

**زمان کل: 1-2 روز کار فعال + زمان نوشتن مقاله**

---

## 🔧 مرحله 1: نصب و راه‌اندازی (1-2 ساعت)

### گام 1.1: محیط Python

```bash
# ایجاد محیط conda
conda create -n sam-pomegranate python=3.9
conda activate sam-pomegranate

# یا با venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# یا
venv\Scripts\activate  # Windows
```

### گام 1.2: نصب وابستگی‌ها

```bash
# نصب PyTorch (با CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# نصب بقیه کتابخانه‌ها
pip install -r requirements.txt

# اگر مشکل داشتید، یکی یکی نصب کنید:
pip install transformers peft opencv-python albumentations
pip install matplotlib seaborn tqdm pandas scikit-learn
pip install pycocotools Pillow
```

### گام 1.3: تست نصب

```bash
python test_setup.py
```

**خروجی مورد انتظار:**
```
✓ ALL TESTS PASSED
🎉 Everything is ready!
```

**اگر خطا گرفتید:**
- بررسی کنید که CUDA نصب شده باشد: `nvidia-smi`
- بررسی کنید که PyTorch با GPU کار می‌کند:
  ```python
  import torch
  print(torch.cuda.is_available())  # باید True باشد
  ```

---

## 📦 مرحله 2: دانلود و آماده‌سازی دیتاست (2-3 ساعت)

### گام 2.1: دانلود دیتاست

**گزینه A: دانلود از Zenodo (توصیه می‌شود)**

1. برو به: https://zenodo.org/records/10715491
2. دانلود کن: `pomegranate_dataset.zip` (~2GB)
3. Extract کن به `./raw_data/`

```bash
mkdir -p raw_data
cd raw_data
# فایل دانلود شده رو اینجا extract کن
unzip pomegranate_dataset.zip
cd ..
```

**گزینه B: استفاده از دیتاست خودت**

اگر دیتاست خودت رو داری، همین ساختار رو بساز:
```
raw_data/
├── images/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
└── annotations.json  (COCO format)
```

### گام 2.2: پردازش دیتاست

```bash
python prepare_dataset.py
```

این اسکریپت:
- ✅ تصاویر رو به 640×480 resize می‌کنه (طبق مقاله اصلی)
- ✅ ماسک‌های binary ایجاد می‌کنه
- ✅ دیتاست رو به train/val/test تقسیم می‌کنه (70/15/15)
- ✅ Dataset statistics ایجاد می‌کنه
- ✅ Sample visualizations می‌سازه

**خروجی مورد انتظار:**
```
DATASET PROCESSING COMPLETED!

Train SET: 280 images
Val SET:   60 images
Test SET:  60 images

✅ Dataset verification passed!
```

### گام 2.3: بررسی دیتاست

```bash
# تست اینکه دیتاست درست آماده شده
python test_setup.py

# نگاه کردن به visualizations
ls data/visualizations/
# باید چند تا تصویر ببینی که mask overlay رو نشون میدن
```

---

## 🚀 مرحله 3: آموزش مدل (4-6 ساعت)

### گام 3.1: آموزش با تنظیمات پیش‌فرض

```bash
# شروع training
python sam_finetuning_pomegranate.py
```

**این چیزی که اتفاق می‌افته:**
```
Epoch 1/50: Train Loss=0.5234, Val IoU=0.7123
Epoch 2/50: Train Loss=0.4567, Val IoU=0.7456
...
✓ New best model! IoU: 0.8301
...
Training completed! Best validation IoU: 0.8456
```

**مصرف منابع:**
- GPU: 10-12GB VRAM
- RAM: 16GB
- زمان: 4-6 ساعت (به GPU بستگی داره)

### گام 3.2: مانیتور کردن Training

**از طریق Terminal:**
```bash
# در یک terminal جدید
watch -n 1 nvidia-smi  # مصرف GPU
```

**از طریق فایل‌های خروجی:**
```bash
# نگاه کردن به نمودارها
ls outputs/sam_finetuned/
# training_curves.png رو باز کن
```

**اگر training خیلی کنده:**
```bash
# کاهش batch size
# در sam_finetuning_pomegranate.py خط ~650:
batch_size = 2  # به جای 4

# یا استفاده از مدل کوچکتر
model_name = 'facebook/sam-vit-base'  # به جای vit-huge
```

### گام 3.3: Early Stopping

مدل خودش بعد از 10 epoch بدون بهبود stop می‌کنه:
```
Early stopping triggered after 32 epochs
Best validation IoU: 0.8456
```

این نرماله! یعنی مدل کاملاً train شده.

---

## 📊 مرحله 4: ارزیابی و مقایسه (30 دقیقه)

### گام 4.1: اجرای Evaluation

```bash
python evaluation_comparison.py
```

**این اسکریپت:**
1. ✅ Fine-tuned SAM رو ارزیابی می‌کنه
2. ✅ Zero-shot SAM رو ارزیابی می‌کنه  
3. ✅ جداول مقایسه می‌سازه
4. ✅ Radar chart می‌سازه
5. ✅ LaTeX table برای مقاله می‌سازه

### گام 4.2: بررسی نتایج

```bash
# فایل‌های ایجاد شده
ls evaluation_results/
```

خواهی دید:
- `comparison_table.png` - جدول مقایسه (برای presentation)
- `radar_comparison.png` - نمودار رادار (برای مقاله)
- `paper_table.tex` - جدول LaTeX (برای مقاله)
- `evaluation_results.json` - نتایج کامل

### گام 4.3: تفسیر نتایج

**نتایج خوب:**
```json
{
  "finetuned_sam": {
    "f1_score": 0.850,      // باید > 0.84 باشه
    "mean_iou_mask": 0.830, // باید > 0.79 باشه
    "ap": 0.720             // باید > 0.60 باشه
  }
}
```

**اگر نتایج پایین بودن:**
1. بررسی کن دیتاست درسته
2. Training رو دوباره با hyperparameter های مختلف اجرا کن
3. Data augmentation رو بیشتر کن

---

## 📝 مرحله 5: نوشتن مقاله (1-2 هفته)

### ساختار پیشنهادی مقاله

#### 1. Abstract (200-250 کلمه)
```
Improvement focus:
- Zero-shot SAM دقت پایین داره (0.767 F1)
- ما با fine-tuning با LoRA بهبودش دادیم
- نتیجه: 0.850 F1 (+8.3% بهبود)
- فقط با 0.36% trainable parameters!
```

#### 2. Introduction (2-3 صفحه)
```
- بحث از مقاله اصلی و محدودیت‌هاش
- SAM چیه و چرا promising هست
- مشکل: zero-shot SAM کافی نیست
- حل: fine-tuning با LoRA
- Contributions:
  1. First fine-tuned SAM for pomegranate
  2. Parameter-efficient با LoRA
  3. Better than zero-shot SAM
```

#### 3. Related Work (2 صفحه)
```
- Fruit segmentation methods
- SAM و Vision Transformers
- Parameter-efficient fine-tuning
- LoRA و PEFT methods
```

#### 4. Methodology (3-4 صفحه)

**4.1 Dataset**
```
- همان دیتاست مقاله اصلی
- 400 images, 4587 fruits
- Train/val/test: 280/60/60
```

**4.2 SAM Architecture**
```
- توضیح SAM
- ViT-base vs ViT-huge
- چرا انتخاب کردیم
```

**4.3 LoRA Fine-tuning** (⭐ اینجا مهمه!)
```python
# کد نشون بده:
lora_config = LoraConfig(
    r=8, lora_alpha=16,
    target_modules=["qkv", "proj"]
)
# توضیح: چرا r=8؟ چرا فقط attention layers؟
```

**4.4 Training Details**
```
- Loss function: Dice + Focal
- Optimizer: AdamW
- Learning rate: 1e-4
- Epochs: 50 (early stopping)
- Data augmentation
```

#### 5. Results (3-4 صفحه)

**5.1 Quantitative Results**

استفاده کن از:
- `evaluation_results/paper_table.tex`
- `evaluation_results/comparison_table.png`
- `evaluation_results/radar_comparison.png`

**جدول اصلی (Table 1):**
```latex
\begin{table}[h]
\caption{Comparison with baseline methods}
% استفاده کن از paper_table.tex
\end{table}
```

**5.2 Qualitative Results**

Sample predictions رو نشون بده:
- موارد موفق
- موارد چالش‌برانگیز (occlusion, lighting)
- مقایسه side-by-side با zero-shot SAM

**5.3 Ablation Study**

اگر وقت داری:
```bash
# Test با LoRA rank های مختلف
python sam_finetuning_pomegranate.py --lora_r 4
python sam_finetuning_pomegranate.py --lora_r 16

# Test با target modules مختلف
# فقط qkv vs qkv+proj vs همه layers
```

#### 6. Discussion (2 صفحه)
```
- چرا کار کرد؟
  → LoRA فقط task-specific features رو یاد میگیره
  → Zero-shot knowledge حفظ میشه
  
- محدودیت‌ها:
  → هنوز pixel-based (not real size)
  → فقط pomegranate
  
- Future work:
  → Depth estimation (گزینه 1 توصیه من بود!)
  → Multi-fruit model
```

#### 7. Conclusion (1 صفحه)
```
- خلاصه کوتاه
- Contributions رو برجسته کن
- Impact: راحت‌تر از Mask R-CNN training
```

### مواد مورد نیاز برای مقاله

✅ **Figures:**
1. Dataset samples (از `data/visualizations/`)
2. Architecture diagram (خودت بکش یا از مقاله SAM بگیر)
3. Training curves (`outputs/sam_finetuned/training_curves.png`)
4. Comparison table (`evaluation_results/comparison_table.png`)
5. Radar chart (`evaluation_results/radar_comparison.png`)
6. Qualitative results (sample predictions)

✅ **Tables:**
1. Dataset statistics (از `data/dataset_statistics.json`)
2. Model comparison (`evaluation_results/paper_table.tex`)
3. Ablation study (اگر انجام دادی)
4. Hyperparameters (از README.md)

---

## 🎯 Checklist قبل از Submit مقاله

### تست‌های نهایی

- [ ] همه اعداد توی مقاله با `evaluation_results.json` مطابقت داره
- [ ] همه figures با کیفیت بالا هستن (300 DPI)
- [ ] کد روی GitHub public شده
- [ ] README کامله و قابل اجراست
- [ ] Dataset citation درسته
- [ ] مقایسه fair هست (همه مدل‌ها روی همون test set)

### کد و داده

- [ ] Code repository آماده: `github.com/your-username/sam-pomegranate`
- [ ] Dataset link: `https://zenodo.org/records/10715491`
- [ ] Pre-trained weights (اختیاری): آپلود به Hugging Face یا Google Drive

### مقاله

- [ ] Abstract واضح و مختصر
- [ ] Introduction engaging هست
- [ ] Methodology قابل تکرار است
- [ ] Results comprehensive هستن
- [ ] Discussion critical هست (نه فقط تعریف!)
- [ ] References کامل
- [ ] Formatting طبق journal guidelines

---

## 💡 نکات طلایی برای مقاله قوی

### 1. مقایسه Fair باشه

```
✅ DO:
- همه مدل‌ها روی همون test set
- همه با همون input size (640×480)
- همه با همون IoU threshold (0.5)

❌ DON'T:
- مقایسه با نتایج گزارش شده توی مقالات دیگه
  (ممکنه test set متفاوت باشه)
```

### 2. Limitations رو بنویس

```
✅ خوب:
"Our method has limitations:
1. Still pixel-based (not real size)
2. Only tested on pomegranate
3. Requires GPU for training"

❌ بد:
"Our method is perfect!"
(هیچ کاری perfect نیست!)
```

### 3. Contribution واضح باشه

```
✅ واضح:
"We propose the first parameter-efficient 
fine-tuning of SAM for fruit segmentation,
achieving +8.3% improvement over zero-shot
with only 0.36% trainable parameters."

❌ مبهم:
"We improved SAM."
```

### 4. Reproducibility

```
✅ قابل تکرار:
- همه hyperparameters مشخص
- کد روی GitHub
- Dataset عمومی
- Random seed ثابت (42)

❌ غیرقابل تکرار:
- "We used some hyperparameters"
- "Code available upon request"
```

---

## 🚨 مشکلات رایج و حل‌ها

### مشکل 1: Out of Memory

```bash
# حل:
batch_size = 1
model_name = 'facebook/sam-vit-base'  # به جای huge
```

### مشکل 2: Training خیلی کند

```bash
# حل:
num_workers = 0  # در DataLoader
pin_memory = False
```

### مشکل 3: Val IoU پایین (<0.75)

```python
# بررسی:
1. Masks درست load میشن؟
2. Data augmentation زیاد نیست؟
3. Learning rate خیلی بالا نیست؟

# حل:
learning_rate = 5e-5  # کمتر کن
augment = False  # موقتاً خاموش کن
```

### مشکل 4: Overfitting

```python
# علائم:
train_loss = 0.1
val_loss = 0.5  # خیلی بیشتر!

# حل:
lora_dropout = 0.1  # افزایش dropout
data augmentation  # بیشتر کن
weight_decay = 0.05  # بیشتر کن
```

---

## 📧 کمک بیشتر

اگر مشکلی داشتی:

1. **Check FAQ** در README.md
2. **Run test_setup.py** برای debugging
3. **GitHub Issues** برای باگ‌ها
4. **Email** برای سوالات خاص

---

## 🎉 موفق باشی!

با این راهنما باید بتونی:
- ✅ پروژه رو از صفر راه بندازی
- ✅ مدل رو train کنی
- ✅ نتایج خوب بگیری
- ✅ مقاله قوی بنویسی

**Good luck! 🚀🍎📝**
