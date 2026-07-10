"""
Grand Challenge 算法容器入口占位脚本

注意：当前版本仅用于验证 Docker 镜像能否成功构建。
正式评测需要接入完整推理链路：
  1. 从 /input 读取输入图像
  2. 运行 TrackRAD1st 推理
  3. 运行 ZeroTune 推理
  4. hybrid_trackrad1st_gate 做 safety gate 融合
  5. 输出 prediction.mha 到 /output

Grand Challenge 路径约定：
  - 输入: /input/images/ct-angiography/<uuid>.mha  (或对应模态)
  - 输出: /output/images/trackrad-tracking/<uuid>.mha
"""

import os
import sys

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"


def main():
    print("[placeholder] Docker build test - no actual inference yet")
    print(f"Input dir exists: {os.path.isdir(INPUT_DIR)}")
    print(f"Output dir exists: {os.path.isdir(OUTPUT_DIR)}")

    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # TODO: 接入完整推理 pipeline
    sys.exit(0)


if __name__ == "__main__":
    main()
