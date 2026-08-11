path = 'medsam2_external_eval.py'
with open(path, 'r', encoding='utf-8') as f: text = f.read()
if '--enable-relocated-selector' not in text:
    target = 'infer.add_argument("--disable-recovery", action="store_true")'
    replacement = 'infer.add_argument("--enable-relocated-selector", action="store_true")\n    infer.add_argument("--relocated-selector-min-score-delta", type=float, default=-0.5)\n    infer.add_argument("--relocated-selector-max-primary-iou", type=float, default=0.85)\n    infer.add_argument("--relocated-selector-min-stable-iou", type=float, default=0.5)\n    ' + target
    text = text.replace(target, replacement)
    with open(path, 'w', encoding='utf-8') as f: f.write(text)
    print("修复成功！参数与新阈值已注入。")
else:
    print("参数已存在。")
