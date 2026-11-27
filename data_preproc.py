
import os
import shutil
from tqdm import tqdm

# ======================== 路径配置 ========================

src_dir = "/project/Shan/MMSAM3D-main/data/AutoPET/Test"
dst_dir = "/project/Shan/RII-Mamba/datasets/AutoPET/Train_Folder"

# 创建目标文件夹
ct_dir = os.path.join(dst_dir, "CT")
mask_dir = os.path.join(dst_dir, "mask")
pet_dir = os.path.join(dst_dir, "PET")

for folder in [ct_dir, mask_dir, pet_dir]:
    os.makedirs(folder, exist_ok=True)

# ======================== 遍历并复制图像 ========================

suffix_map = {
    "_CT.png": ct_dir,
    "_mask.png": mask_dir,
    "_PET.png": pet_dir
}

counts = {"CT": 0, "mask": 0, "PET": 0}
skipped = 0

for root, dirs, files in os.walk(src_dir):
    for file in files:
        if not file.endswith(".png"):
            continue

        for suffix, target_dir in suffix_map.items():
            if file.endswith(suffix):
                src_path = os.path.join(root, file)
                dst_path = os.path.join(target_dir, file)

                shutil.copy2(src_path, dst_path)

                key = suffix.replace(".png", "").replace("_", "")
                counts[key] += 1
                break
        else:
            skipped += 1

# ======================== 统计结果 ========================

print("\n========== AutoPET Dataset Copy Summary ==========")
print(f"CT images:   {counts['CT']}")
print(f"Mask images: {counts['mask']}")
print(f"PET images:  {counts['PET']}")
print(f"Skipped:     {skipped}")
print(f"\nOutput directory: {dst_dir}")
print("==================================================")



import os
import shutil
import numpy as np
from PIL import Image
from tqdm import tqdm

# ======================== 路径配置 ========================

src_dir = "/project/Shan/RII-Mamba/datasets/AutoPET/Train_Folder"

src_mask = os.path.join(src_dir, "mask")
src_ct = os.path.join(src_dir, "CT")
src_pet = os.path.join(src_dir, "PET")

tiny_dir = "/project/Shan/RII-Mamba/datasets/AutoPET_tiny/Train_Folder"
small_dir = "/project/Shan/RII-Mamba/datasets/AutoPET_small/Train_Folder"

# 分类阈值
threshold = 0.0003

# 创建目标文件夹
for base_dir in [tiny_dir, small_dir]:
    for folder in ["mask", "CT", "PET"]:
        os.makedirs(os.path.join(base_dir, folder), exist_ok=True)

# ======================== 遍历 Mask 并分类 ========================

counts = {
    "tiny": 0,
    "small": 0,
    "missing_ct": 0,
    "missing_pet": 0,
    "empty_mask": 0
}

for mask_name in tqdm(sorted(os.listdir(src_mask))):

    if not mask_name.endswith(".png"):
        continue

    mask_path = os.path.join(src_mask, mask_name)

    # 读取 Mask
    mask = np.array(Image.open(mask_path).convert("L"))

    # 计算前景像素占比
    foreground_pixels = np.count_nonzero(mask > 0)
    total_pixels = mask.shape[0] * mask.shape[1]

    if foreground_pixels == 0:
        counts["empty_mask"] += 1
        continue

    ratio = foreground_pixels / total_pixels

    # 根据阈值分类
    if ratio <= threshold:
        category = "tiny"
        target_dir = tiny_dir
    else:
        category = "small"
        target_dir = small_dir

    # 复制 Mask
    shutil.copy2(
        mask_path,
        os.path.join(target_dir, "mask", mask_name)
    )

    # 获取对应 CT 和 PET 文件名
    prefix = mask_name.replace("_mask.png", "")

    ct_name = prefix + "_CT.png"
    pet_name = prefix + "_PET.png"

    ct_path = os.path.join(src_ct, ct_name)
    pet_path = os.path.join(src_pet, pet_name)

    # 同步复制 CT
    if os.path.exists(ct_path):
        shutil.copy2(
            ct_path,
            os.path.join(target_dir, "CT", ct_name)
        )
    else:
        counts["missing_ct"] += 1

    # 同步复制 PET
    if os.path.exists(pet_path):
        shutil.copy2(
            pet_path,
            os.path.join(target_dir, "PET", pet_name)
        )
    else:
        counts["missing_pet"] += 1

    counts[category] += 1

# ======================== 统计结果 ========================

print("\n========== AutoPET Lesion Classification ==========")
print(f"Tiny lesions:  {counts['tiny']}")
print(f"Small lesions: {counts['small']}")
print(f"Empty masks:   {counts['empty_mask']}")
print(f"Missing CT:    {counts['missing_ct']}")
print(f"Missing PET:   {counts['missing_pet']}")
print(f"Threshold:     {threshold}")
print(f"\nTiny output:   {tiny_dir}")
print(f"Small output:  {small_dir}")
print("====================================================")
