"""
从 vggss_train_heatmaps_norm.h5 生成 all_mix_vggss.csv
格式：video_id1,video_id2（无列名）
"""
import h5py
import csv
from tqdm import tqdm

def generate_mix_csv(h5_path, output_csv_path):
    """
    从 HDF5 文件中提取 video_id 配对信息并保存为 CSV

    Args:
        h5_path: HDF5 文件路径
        output_csv_path: 输出 CSV 文件路径
    """
    print(f"正在读取 HDF5 文件: {h5_path}")

    with h5py.File(h5_path, 'r') as h5_file:
        video_ids = list(h5_file.keys())
        print(f"找到 {len(video_ids)} 个样本")

        # 解析并写入 CSV
        print(f"正在生成 CSV 文件: {output_csv_path}")
        with open(output_csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)

            for video_id in tqdm(video_ids, desc="写入 CSV"):
                # 分割 video_id（格式: "videoID1+videoID2"）
                parts = video_id.split('+')
                if len(parts) == 2:
                    video_id1, video_id2 = parts
                    writer.writerow([video_id1, video_id2])
                else:
                    print(f"\n⚠️  跳过格式异常的 video_id: {video_id}")

    print(f"✅ CSV 文件生成完成！")
    print(f"   输出文件: {output_csv_path}")
    print(f"   共写入 {len(video_ids)} 行")

if __name__ == '__main__':
    h5_path = './vggss_train_heatmaps_norm.h5'
    output_csv_path = './all_mix_vggss.csv'

    print("=" * 80)
    print("生成 all_mix_vggss.csv")
    print("=" * 80)

    generate_mix_csv(h5_path, output_csv_path)

    # 显示前 10 行作为验证
    print("\n" + "=" * 80)
    print("CSV 文件预览（前 10 行）")
    print("=" * 80)
    with open(output_csv_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 10:
                break
            print(f"{i+1}. {line.strip()}")
