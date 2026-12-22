# 角色圖庫

每個角色一個資料夾：`media/<角色id>/`，裡面放圖檔（png/jpg/gif/webp，單檔 ≤ `media.max_file_mb`），並在 `index.yaml` 登記：

```yaml
- file: happy_cat.png
  tags: [開心, 貓]
  description: 一隻瞇著眼睛的黑貓      # 可省略 → 視覺模型自動描述一次
  mood: 開心                            # 可省略
```

本專案不附任何圖檔，請自行放入你有權使用的圖片。登記了但檔案不存在的項目會被略過，`python app.py --check` 會列出來。
改 `index.yaml` 後不需重啟（依檔案修改時間重新載入）。
