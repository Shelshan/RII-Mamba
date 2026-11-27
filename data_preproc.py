import os
from PIL import Image
import numpy as np

# Directory paths
mask_dir = r"/project/Shan/RII-Mamba/datasets/PCLT20K_tiny/Train_Folder/mask"
pet_dir = r"/project/Shan/RII-Mamba/datasets/PCLT20K_tiny/Train_Folder/PET"
output_file = r"/project/Shan/RII-Mamba/datasets/PCLT20K_tiny/Train_Folder/mask_ratio.txt"

threshold = 0.0003  # Foreground ratio threshold

with open(output_file, 'w', encoding='utf-8') as f:
    for filename in os.listdir(mask_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
            mask_path = os.path.join(mask_dir, filename)
            try:
                img = Image.open(mask_path).convert('L')  # Convert to grayscale
                mask = np.array(img)
            except Exception as e:
                print(f"Failed to read image: {mask_path}, Error: {e}")
                continue

            total_pixels = mask.size
            foreground_pixels = np.count_nonzero(mask)
            ratio = foreground_pixels / total_pixels

            # Write results to the text file
            line = f"{filename}: {ratio:.6f}\n"
            f.write(line)
            print(line.strip())

            # Delete the mask and its corresponding PET image if the ratio is below the threshold
            if ratio <= threshold:
                # Delete mask image
                try:
                    os.remove(mask_path)
                    print(f"Deleted mask: {filename}")
                except Exception as e:
                    print(f"Failed to delete mask: {filename}, Error: {e}")

                # Construct the corresponding PET filename
                pet_filename = filename.replace('_mask', '_PET')
                pet_path = os.path.join(pet_dir, pet_filename)
                if os.path.exists(pet_path):
                    try:
                        os.remove(pet_path)
                        print(f"Deleted PET image: {pet_filename}")
                    except Exception as e:
                        print(f"Failed to delete PET image: {pet_filename}, Error: {e}")
                else:
                    print(f"Corresponding PET image not found: {pet_filename}")

print(f"Processing completed. Results saved to {output_file}")


# import os
# from PIL import Image
# import numpy as np

# # 文件夹路径
# mask_dir = r"/project/Shan/RII-Mamba/datasets/PCLT20K_tiny/Train_Folder/mask"
# pet_dir = r"/project/Shan/RII-Mamba/datasets/PCLT20K_tiny/Train_Folder/PET"
# output_file = r"/project/Shan/RII-Mamba/datasets/PCLT20K_tiny/Train_Folder/mask_ratio.txt"

# threshold = 0.0003  # 前景占比阈值

# with open(output_file, 'w', encoding='utf-8') as f:
#     for filename in os.listdir(mask_dir):
#         if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
#             mask_path = os.path.join(mask_dir, filename)
#             try:
#                 img = Image.open(mask_path).convert('L')  # 转灰度
#                 mask = np.array(img)
#             except Exception as e:
#                 print(f"无法读取图像: {mask_path}, 错误: {e}")
#                 continue

#             total_pixels = mask.size
#             foreground_pixels = np.count_nonzero(mask)
#             ratio = foreground_pixels / total_pixels

#             # 写入 txt
#             line = f"{filename}: {ratio:.6f}\n"
#             f.write(line)
#             print(line.strip())

#             # 如果低于阈值，删除 mask 图像和对应的 PET 图像
#             if ratio <= threshold:
#                 # 删除 mask
#                 try:
#                     os.remove(mask_path)
#                     print(f"已删除 mask: {filename}")
#                 except Exception as e:
#                     print(f"删除 mask 失败: {filename}, 错误: {e}")

#                 # 构造对应 PET 文件名
#                 pet_filename = filename.replace('_mask', '_PET')
#                 pet_path = os.path.join(pet_dir, pet_filename)
#                 if os.path.exists(pet_path):
#                     try:
#                         os.remove(pet_path)
#                         print(f"已删除 PET: {pet_filename}")
#                     except Exception as e:
#                         print(f"删除 PET 失败: {pet_filename}, 错误: {e}")
#                 else:
#                     print(f"对应 PET 文件不存在: {pet_filename}")

# print(f"处理完成，结果已保存到 {output_file}")
