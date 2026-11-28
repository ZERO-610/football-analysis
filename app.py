# -*- coding: utf-8 -*-
"""
英超入球大小 2.5 及角球大小 9.5 賽前分析程式
資料來源：Football-Data.co.uk 公開 CSV
模型：主客場攻防調整 Poisson（入球）／負二項基準（角球）
回測：時間順序走步回測；每場只使用當時已完場資料
"""

import io
import math
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="英超入球及角球分析",
    page_icon="⚽",
    layout="wide",
)

APP_VERSION = "OU-CORNER v1.0"
HONG_KONG_TZ = "Asia/Hong_Kong"

# 英超在 Football-Data.co.uk 的代碼是 E0
LEAGUE_CODE = "E0"
SEASONS = ["2324", "2425", "2526", "2627"]
DATA_DIR = "data"
CACHE_HOURS = 12

GOAL_LINE = 2.5
CORNER_LINE = 9.5
MIN_HISTORY = 8
MAX_HISTORY = 60


# ---------------------------------------------------------------
# 串流快取
# ---------------------------------------------------------------

@st.cache_data(ttl=3600 * CACHE_HOURS, show_spinner="正在下載及整理英超歷史資料…")
def load_football_data() -> pd.DataFrame:
    """下載、合併及清洗 Football-Data.co.uk 英超 CSV。"""
    os.makedirs(DATA_DIR, exist_ok=True)
    frames = []

    for season in SEASONS:
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{LEAGUE_CODE}.csv"
        cache_path = os.path.join(DATA_DIR, f"{LEAGUE_CODE}_{season}.csv")

        try:
            if os.path.exists(cache_path):
                with open(cache_path, "rb") as f:
                    raw = f.read()
            else:
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                raw = response.content
                with open(cache_path, "wb") as f:
                    f.write(raw)
        except Exception as exc:
            st.warning(f"未能下載 {season} 賽季：{exc}")
            continue

        try:
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        except Exception as exc:
            st.warning(f"未能讀取 {season} 賽季 CSV：{exc}")
            continue

        required = [
            "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
            "HC", "AC", "B365H", "B365D", "B365A"
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            st.warning(f"{season} 賽季缺少欄位：{', '.join(missing)}")
            continue

        df = df[required].copy()
        df["Season"] = f"20{season[:2]}-{season[2:]}"

        frames.append(df)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    for col in ["FTHG", "FTAG", "HC", "AC"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df = df.sort_values("Date").reset_index(drop=True)

    # 同一日期、主隊、客隊只保留一次
    df = df.drop_duplicates(
        subset=["Date", "HomeTeam", "AwayTeam"],
        keep="last",
    ).reset_index(drop=True)

    df["TotalGoals"] = df["FTHG"] + df["FTAG"]
    df["TotalCorners"] = df["HC"] + df["AC"]
    df["GoalsOver25"] = (df["TotalGoals"] > GOAL_LINE).astype(int)
    df["CornersOver95"] = (df["TotalCorners"] > CORNER_LINE).astype(int)
    df["GoalsDataComplete"] = True
    df["CornersDataComplete"] = df["HC"].notna() & df["AC"].notna()

    df["DataDownloadedAt"] = datetime.now(timezone.utc).isoformat()
    return df


# ---------------------------------------------------------------
# 統計工具
# ---------------------------------------------------------------

def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def poisson_cdf(k: int, lam: float) -> float:
    return sum(poisson_pmf(i, lam) for i in range(k + 1))


def goals_over_probability(lam_home: float, lam_away: float, line: float) -> float:
    """以主客隊入球獨立 Poisson 計算總入球大於指定盤線的概率。"""
    max_goals = 12
    over = 0.0

    for home_goals in range(max_goals + 1):
        p_home = poisson_pmf(home_goals, lam_home)
        for away_goals in range(max_goals + 1):
            if home_goals + away_goals > line:
                over += p_home * poisson_pmf(away_goals, lam_away)

    return min(1.0, max(0.0, over))


def corners_over_probability(
    lam_home: float,
    lam_away: float,
    line: float,
    dispersion: float = 1.25,
) -> float:
    """
    以總角球均值及負二項式分散參數計算大於指定盤線的概率。
    dispersion > 1 表示比 Poisson 更分散。
    """
    lam_total = max(0.1, lam_home + lam_away)

    # 負二項式參數 r 可為小數，因此不可使用 math.comb()
    r = lam_total / max(0.05, dispersion - 1.0)
    p = dispersion / (dispersion + lam_total)

    def negbin_pmf(k: int) -> float:
        log_comb = (
            math.lgamma(k + r)
            - math.lgamma(k + 1)
            - math.lgamma(r)
        )
        log_pmf = (
            log_comb
            + r * math.log(p)
            + k * math.log(1.0 - p)
        )
        return math.exp(log_pmf)

    max_corners = 40

    under = 0.0
    for k in range(max_corners + 1):
        under += negbin_pmf(k)

    # 防止浮點誤差令概率超出 0 至 1
    under = min(1.0, max(0.0, under))

    return 1.0 - under


def decimal_odds_implied_probability(odds: float) -> float:
    if odds is None or odds <= 1.0:
        return np.nan
    return 1.0 / odds


def expected_value(model_probability: float, odds: float) -> float:
    """每 1 單位投注的期望回報；未計佣金、限額及模型不確定性。"""
    if odds is None or odds <= 1.0:
        return np.nan
    return model_probability * odds - 1.0


# ---------------------------------------------------------------
# 賽前攻防及角球特徵
# ---------------------------------------------------------------

def team_recent_features(
    history: pd.DataFrame,
    team: str,
    as_home: bool,
    market: str,
) -> dict:
    """
    使用該隊最近 MAX_HISTORY 場已完場比賽計算：
    - 入球：主場／客場攻擊及防守強度
    - 角球：主場／客場取得及被取得角球
    只使用 history 內已完場資料，因此可用於時間順序回測。
    """
    if as_home:
        team_matches = history[history["HomeTeam"] == team].tail(MAX_HISTORY)
    else:
        team_matches = history[history["AwayTeam"] == team].tail(MAX_HISTORY)

    if len(team_matches) < MIN_HISTORY:
        return {
            "sample": len(team_matches),
            "attack": np.nan,
            "defense": np.nan,
            "corners_for": np.nan,
            "corners_against": np.nan,
        }

    if market == "goals":
        if as_home:
            attack = team_matches["FTHG"].mean()
            defense = team_matches["FTAG"].mean()
        else:
            attack = team_matches["FTAG"].mean()
            defense = team_matches["FTHG"].mean()
    else:
        if as_home:
            corners_for = team_matches["HC"].mean()
            corners_against = team_matches["AC"].mean()
        else:
            corners_for = team_matches["AC"].mean()
            corners_against = team_matches["HC"].mean()

        if pd.isna(corners_for) or pd.isna(corners_against):
            return {
                "sample": len(team_matches),
                "attack": np.nan,
                "defense": np.nan,
                "corners_for": np.nan,
                "corners_against": np.nan,
            }

        return {
            "sample": len(team_matches),
            "attack": np.nan,
            "defense": np.nan,
            "corners_for": corners_for,
            "corners_against": corners_against,
        }

    return {
        "sample": len(team_matches),
        "attack": attack,
        "defense": defense,
        "corners_for": np.nan,
        "corners_against": np.nan,
    }


def predict_match(
    history: pd.DataFrame,
    home_team: str,
    away_team: str,
    market: str,
) -> dict:
    """
    history 必須只包含「開賽前已完場」的比賽。
    """
    league_mean_goals = history["TotalGoals"].mean() / 2.0
    league_mean_corners = history["TotalCorners"].mean() / 2.0

    home_features = team_recent_features(history, home_team, True, market)
    away_features = team_recent_features(history, away_team, False, market)

    if market == "goals":
        if home_features["sample"] < MIN_HISTORY or away_features["sample"] < MIN_HISTORY:
            return {"status": "資料不足", "reason": "任一隊近況樣本少於 8 場"}

        # 簡化攻防調整：
        # 主隊預期入球 = 聯賽平均 x 主隊攻擊 / 聯賽平均 x 客隊防守 / 聯賽平均
        lam_home = (
            league_mean_goals
            * (home_features["attack"] / league_mean_goals)
            * (away_features["defense"] / league_mean_goals)
        )
        lam_away = (
            league_mean_goals
            * (away_features["attack"] / league_mean_goals)
            * (home_features["defense"] / league_mean_goals)
        )

        lam_home = float(np.clip(lam_home, 0.15, 4.5))
        lam_away = float(np.clip(lam_away, 0.15, 4.5))

        over_probability = goals_over_probability(lam_home, lam_away, GOAL_LINE)

        return {
            "status": "有概率、無價格",
            "market": "入球大小",
            "line": GOAL_LINE,
            "home_expected": lam_home,
            "away_expected": lam_away,
            "total_expected": lam_home + lam_away,
            "over_probability": over_probability,
            "under_probability": 1.0 - over_probability,
            "home_sample": home_features["sample"],
            "away_sample": away_features["sample"],
        }

    if (
        home_features["sample"] < MIN_HISTORY
        or away_features["sample"] < MIN_HISTORY
        or pd.isna(home_features["corners_for"])
        or pd.isna(away_features["corners_for"])
    ):
        return {"status": "資料不足", "reason": "任一隊角球樣本少於 8 場或角球資料缺失"}

    lam_home_corners = (
        league_mean_corners
        * (home_features["corners_for"] / league_mean_corners)
        * (away_features["corners_against"] / league_mean_corners)
    )
    lam_away_corners = (
        league_mean_corners
        * (away_features["corners_for"] / league_mean_corners)
        * (home_features["corners_against"] / league_mean_corners)
    )

    lam_home_corners = float(np.clip(lam_home_corners, 0.3, 9.0))
    lam_away_corners = float(np.clip(lam_away_corners, 0.3, 9.0))

    over_probability = corners_over_probability(
        lam_home_corners,
        lam_away_corners,
        CORNER_LINE,
    )

    return {
        "status": "有概率、無價格",
        "market": "角球大小",
        "line": CORNER_LINE,
        "home_expected": lam_home_corners,
        "away_expected": lam_away_corners,
        "total_expected": lam_home_corners + lam_away_corners,
        "over_probability": over_probability,
        "under_probability": 1.0 - over_probability,
        "home_sample": home_features["sample"],
        "away_sample": away_features["sample"],
    }


# ---------------------------------------------------------------
# 時間順序回測
# ---------------------------------------------------------------

def walk_forward_backtest(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """
    每場比賽只使用較早日期的已完場資料。
    沒有足夠近況樣本、或角球資料缺失的場次，不列入回測。
    """
    records = []
    df = df.sort_values("Date").reset_index(drop=True)

    for i in range(len(df)):
        match = df.iloc[i]
        history = df.iloc[:i]

        prediction = predict_match(
            history,
            match["HomeTeam"],
            match["AwayTeam"],
            market,
        )

        if prediction["status"] != "有概率、無價格":
            continue

        actual = (
            match["TotalGoals"] if market == "goals" else match["TotalCorners"]
        )
        actual_over = (
            match["GoalsOver25"] if market == "goals" else match["CornersOver95"]
        )

        model_over = prediction["over_probability"]
        brier_over = (model_over - actual_over) ** 2

        records.append(
            {
                "Date": match["Date"],
                "Season": match["Season"],
                "HomeTeam": match["HomeTeam"],
                "AwayTeam": match["AwayTeam"],
                "ActualTotal": actual,
                "ActualOver": actual_over,
                "ModelOverProbability": model_over,
                "ModelUnderProbability": 1.0 - model_over,
                "BrierScoreOver": brier_over,
                "HomeExpected": prediction["home_expected"],
                "AwayExpected": prediction["away_expected"],
                "TotalExpected": prediction["total_expected"],
            }
        )

    return pd.DataFrame(records)


def calibration_table(results: pd.DataFrame, bins=None) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()

    if bins is None:
        bins = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0001]

    results = results.copy()
    results["ProbabilityBucket"] = pd.cut(
        results["ModelOverProbability"],
        bins=bins,
        right=False,
        include_lowest=True,
    )

    calibration = (
        results.groupby("ProbabilityBucket", observed=True)
        .agg(
            Matches=("ActualOver", "count"),
            AverageModelOver=("ModelOverProbability", "mean"),
            ActualOverRate=("ActualOver", "mean"),
            AverageBrier=("BrierScoreOver", "mean"),
        )
        .reset_index()
    )

    calibration["CalibrationGap"] = (
        calibration["ActualOverRate"] - calibration["AverageModelOver"]
    )
    return calibration


# ---------------------------------------------------------------
# 介面
# ---------------------------------------------------------------

st.title("英超入球及角球賽前分析")
st.caption(
    f"模型版本：{APP_VERSION}｜市場：全場入球 {GOAL_LINE}、全場角球 {CORNER_LINE}｜"
    "資料來源：Football-Data.co.uk 公開 CSV"
)

df = load_football_data()

if df.empty:
    st.error("未能載入任何英超歷史資料。請檢查網絡連線，或確認 Football-Data.co.uk 的 CSV 下載連結及欄位。")
    st.stop()

latest_match_date = df["Date"].max()
st.info(
    f"已載入 {len(df):,} 場英超紀錄；最新已完場比賽日期："
    f"{latest_match_date.strftime('%Y-%m-%d')}（香港時間顯示以來源日期為準）。"
)

tab_analysis, tab_backtest, tab_quality = st.tabs(
    ["賽事分析", "回測", "資料品質"]
)

with tab_analysis:
    st.subheader("模擬對賽分析")
    st.caption(
        "第一版尚未接入已核實的未來賽程。以下為手選球隊的模擬對賽；"
        "它使用截至最新已完場比賽的資料，不代表已確認的未來賽程。"
    )

    teams = sorted(
        pd.unique(
            pd.concat([df["HomeTeam"], df["AwayTeam"]], ignore_index=True)
        )
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        home_team = st.selectbox("主隊", teams, index=0)
    with col2:
        away_team = st.selectbox("客隊", teams, index=min(1, len(teams) - 1))
    with col3:
        market = st.selectbox(
            "市場",
            ["入球大小 2.5", "角球大小 9.5"],
        )

    market_key = "goals" if market.startswith("入球") else "corners"

    col_odds_over, col_odds_under = st.columns(2)
    with col_odds_over:
        odds_over = st.number_input(
            "大盤十進制賠率（可留空）",
            min_value=1.01,
            max_value=100.0,
            value=None,
            step=0.01,
            help="只在你已核實實際賠率後填寫；沒有賠率時，程式只輸出概率，不輸出期望回報。",
        )
    with col_odds_under:
        odds_under = st.number_input(
            "小盤十進制賠率（可留空）",
            min_value=1.01,
            max_value=100.0,
            value=None,
            step=0.01,
        )

    if st.button("產生分析", type="primary"):
        prediction = predict_match(df, home_team, away_team, market_key)

        if prediction["status"] != "有概率、無價格":
            st.error(
                f"資料不足，不輸出預測。原因：{prediction.get('reason', '未提供')}"
            )
        else:
            st.success("已產生概率估計；如未填寫已核實賠率，這不是投注價值判斷。")

            metric_cols = st.columns(4)
            metric_cols[0].metric(
                "預期總數",
                f"{prediction['total_expected']:.2f}",
            )
            metric_cols[1].metric(
                "大盤概率",
                f"{prediction['over_probability'] * 100:.1f}%",
            )
            metric_cols[2].metric(
                "小盤概率",
                f"{prediction['under_probability'] * 100:.1f}%",
            )
            metric_cols[3].metric(
                "盤線",
                f"{prediction['line']}",
            )

detail = pd.DataFrame(
    [
        {
            "球隊": "主隊",
            "預期貢獻": f"{prediction['home_expected']:.2f}",
            "近況樣本": f"{prediction['home_sample']} 場",
        },
        {
            "球隊": "客隊",
            "預期貢獻": f"{prediction['away_expected']:.2f}",
            "近況樣本": f"{prediction['away_sample']} 場",
        },
    ]
)

            st.markdown("#### 模型輸入")

            detail = pd.DataFrame(
                [
                    {
                        "球隊": "主隊",
                        "預期貢獻": f"{prediction['home_expected']:.2f}",
                        "近況樣本": f"{prediction['home_sample']} 場",
                    },
                    {
                        "球隊": "客隊",
                        "預期貢獻": f"{prediction['away_expected']:.2f}",
                        "近況樣本": f"{prediction['away_sample']} 場",
                    },
                ]
            )

            st.dataframe(detail, use_container_width=True)

            if market_key == "goals":
                st.markdown("#### 入球解讀")
                st.write(
                    "主隊預期入球與客隊預期入球相加為預期總入球。"
                    "大 2.5 概率由主、客隊入球獨立 Poisson 分布計算。"
                )
            else:
                st.markdown("#### 角球解讀")
                st.write(
                    "角球模型使用主隊取得角球、客隊被取得角球，"
                    "以及客隊取得角球、主隊被取得角球作雙向調整；"
                    "總角球以負二項式分散參數 1.25 估計，比 Poisson 更保留波動。"
                )

            st.markdown("#### 投注價值")
            if odds_over:
                ev_over = expected_value(prediction["over_probability"], odds_over)
                st.metric(
                    "大盤期望回報（每 1 單位）",
                    f"{ev_over:+.3f}",
                    delta="有價值" if ev_over > 0 else "無價值",
                )
            else:
                st.info("未填寫大盤賠率：只顯示概率，不判斷投注價值。")

            if odds_under:
                ev_under = expected_value(prediction["under_probability"], odds_under)
                st.metric(
                    "小盤期望回報（每 1 單位）",
                    f"{ev_under:+.3f}",
                    delta="有價值" if ev_under > 0 else "無價值",
                )
            else:
                st.info("未填寫小盤賠率：只顯示概率，不判斷投注價值。")

            st.caption(
                "期望回報只按模型概率及你填寫的賠率計算，未計佣金、限額、"
                "模型估計誤差及實際可成交價格；不等於保證盈利。"
            )

with tab_backtest:
    st.subheader("時間順序回測")
    st.caption(
        "每場只使用該場開賽前已完場的歷史資料；沒有足夠樣本或角球資料缺失的場次會被剔除。"
    )

    col_market, col_season = st.columns(2)
    with col_market:
        backtest_market = st.selectbox(
            "回測市場",
            ["入球大小 2.5", "角球大小 9.5"],
            key="backtest_market",
        )
    with col_season:
        selected_season = st.selectbox(
            "賽季",
            ["全部賽季"] + sorted(df["Season"].unique(), reverse=True),
            key="backtest_season",
        )

    market_key = "goals" if backtest_market.startswith("入球") else "corners"

    if st.button("執行回測", type="primary", key="run_backtest"):
        with st.spinner("正在按時間順序回測…"):
            results = walk_forward_backtest(df, market_key)

        if results.empty:
            st.warning("沒有符合最低樣本要求的回測場次。")
        else:
            if selected_season != "全部賽季":
                results = results[results["Season"] == selected_season]

            if results.empty:
                st.warning("所選賽季沒有符合條件的回測場次。")
            else:
                overall_brier = results["BrierScoreOver"].mean()
                hit_rate = results["ActualOver"].mean()
                avg_model = results["ModelOverProbability"].mean()

                st.metric("回測場次", f"{len(results):,}")
                st.metric("平均 Brier score（大盤）", f"{overall_brier:.4f}")
                st.metric("實際開大比例", f"{hit_rate * 100:.1f}%")
                st.metric("平均模型大盤概率", f"{avg_model * 100:.1f}%")

                st.markdown("#### 概率校準")
                st.dataframe(
                    calibration_table(results),
                    use_container_width=True,
                )

                st.markdown("#### 最近回測紀錄")
                st.dataframe(
                    results.tail(20)[
                        [
                            "Date", "HomeTeam", "AwayTeam",
                            "ActualTotal", "ActualOver",
                            "ModelOverProbability", "BrierScoreOver",
                        ]
                    ],
                    use_container_width=True,
                )

                csv_buffer = io.StringIO()
                results.to_csv(csv_buffer, index=False)
                st.download_button(
                    "下載回測結果 CSV",
                    data=csv_buffer.getvalue().encode("utf-8-sig"),
                    file_name=f"backtest_{market_key}.csv",
                    mime="text/csv",
                )

with tab_quality:
    st.subheader("資料品質")

    st.markdown("#### 賽季覆蓋")
    quality = (
        df.groupby("Season")
        .agg(
            Matches=("Date", "count"),
            GoalsComplete=("GoalsDataComplete", "sum"),
            CornersComplete=("CornersDataComplete", "sum"),
            MissingCorners=("CornersDataComplete", lambda x: (~x).sum()),
        )
        .reset_index()
    )
    quality["CornerMissingRate"] = (
        quality["MissingCorners"] / quality["Matches"]
    )
    st.dataframe(quality, use_container_width=True)

    st.markdown("#### 資料來源")
    st.write(
        "資料來源：Football-Data.co.uk 英超 CSV。"
        "程式會快取已下載檔案；如來源更新，請刪除 `data/` 資料夾後重新啟動。"
    )
    st.write(
        "模型限制：第一版未使用 xG、傷停、正選、賽程密度、裁判及即場資料；"
        "角球模型亦未按對手踢法、比賽情境及近期戰術變化作細緻調整。"
    )

    st.markdown("#### 部署注意")
    st.write(
        "如日後接入 API-Football 等服務，API 金鑰應放在 Streamlit Secrets，"
        "不可寫入原始碼或提交到 GitHub。"
    )

st.divider()
st.caption(
    "本程式提供統計分析及概率估計，不構成投資、投注或財務建議；"
    "沒有已核實賠率時，不輸出投注價值判斷。"
)
