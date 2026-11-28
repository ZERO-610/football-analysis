# 英超入球及角球賽前分析

第一版只分析英超：
- 全場入球大小 2.5
- 全場角球大小 9.5

資料來源為 Football-Data.co.uk 公開 CSV。
程式會自動下載並快取資料；缺失角球不會被當作 0。

## 本地執行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit 部署

1. 將 `app.py`、`requirements.txt`、`README.md` 上傳至 GitHub。
2. 在 Streamlit Community Cloud 選擇該 GitHub 儲存庫。
3. Main file path 填 `app.py`。
4. 部署後，在「賽事分析」選擇主客隊及市場，即可產生概率。
5. 只有在已核實實際賠率後，才填寫賠率欄位；否則程式只顯示概率。

## 重要限制

- 未來賽程尚未接入，目前為手選球隊的模擬對賽。
- 未使用 xG、傷停、正選、賽程密度、裁判及即場資料。
- 沒有歷史角球盤線及賠率，因此不能計算真實歷史 ROI。
- 回測使用時間順序走步方法，避免用未來資料預測過去比賽。
