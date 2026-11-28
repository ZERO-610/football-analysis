# -*- coding: utf-8 -*-
"""
英超入球及角球賽前分析程式
資料來源：Football-Data.co.uk 公開 CSV
功能：
- 全場入球大小：1.5 / 2.5 / 3.5
- 半場入球大小：0.5 / 1.5 / 2.5
- 全場角球大小：8.5 / 9.5 / 10.5
- 半場角球大小：3.5 / 4.5 / 5.5（暫無上半場角球資料來源，只顯示資料不足）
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

APP_VERSION = "OU-CORNER v1.1"
LEAGUE_CODE = "E0"
SEASONS = ["2324", "2425", "2526", "2627"]
DATA_DIR = "data"
CACHE_HOURS = 12

# 可選盤線
GOAL_LINES = [1.5, 2.5, 3.5]
HT_GOAL_LINES = [0.5, 1.5, 2.5]
CORNER_LINES = [8.5, 9.5, 10.5]
HT_CORNER_LINES = [3.5, 4.5, 5.5]

MIN_HISTORY = 8
MAX_HISTORY = 60


# ---------------------------------------------------------------
# 資料下載及清洗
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
            season_df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        except Exception as exc:
            st.warning(f"未能讀取 {season} 賽季 CSV：{exc}")
            continue

        required = [
            "Date", "HomeTeam", "AwayTeam",
            "FTHG", "FTAG", "HTHG", "HTAG",
            "HC", "AC"
        ]

        missing = [col for col in required if col not in season_df.columns]
        if missing:
            st.warning(f"{season} 賽季缺少欄位：{', '.join(missing)}")
            continue

        season_df = season_df[required].copy()
        season_df["Season"] = f"20{season[:2]}-{season[2:]}"
        frames.append(season_df)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

    numeric_columns = [
        "FTHG", "FTAG", "HTHG", "HTAG", "HC", "AC"
    ]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    )
    df = df.sort_values("Date").reset_index(drop=True)

    df = df.drop_duplicates(
        subset=["Date", "HomeTeam", "AwayTeam"],
        keep="last",
    ).reset_index(drop=True)

    df["TotalGoals"] = df["FTHG"] + df["FTAG"]
    df["HTTotalGoals"] = df["HTHG"] + df["HTAG"]
    df["TotalCorners"] = df["HC"] + df["AC"]

    df["GoalsDataComplete"] = True
    df["HTGoalsDataComplete"] = (
        df["HTHG"].notna() & df["HTAG"].notna()
    )
    df["CornersDataComplete"] = df["HC"].notna() & df["AC"].notna()
    df["HTCornersDataComplete"] = False

    df["DataDownloadedAt"] = datetime.now(timezone.utc).isoformat()
    return df


# ---------------------------------------------------------------
# 概率工具
# ---------------------------------------------------------------

def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def goals_over_probability(
    lam_home: float,
    lam_away: float,
    line: float,
) -> float:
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

    under = min(1.0, max(0.0, under))
    return 1.0 - under


def expected_value(model_probability: float, odds: float) -> float:
    """每 1 單位投注的期望回報；未計佣金、限額及模型不確定性。"""
    if odds is None or odds <= 1.0:
        return np.nan
    return model_probability * odds - 1.0


# ---------------------------------------------------------------
# 特徵計算
# ---------------------------------------------------------------

def team_goals_features(
    history: pd.DataFrame,
    team: str,
    as_home: bool,
    period: str,
) -> dict:
    """
    period = full_time 或 half_time
    計算該隊最近 MAX_HISTORY 場的攻擊及防守強度。
    """
    if as_home:
        team_matches = history[history["HomeTeam"] == team].tail(MAX_HISTORY)
    else:
        team_matches = history[history["AwayTeam"] == team].tail(MAX_HISTORY)

    sample = len(team_matches)

    if sample < MIN_HISTORY:
        return {
            "sample": sample,
            "attack": np.nan,
            "defense": np.nan,
        }

    if period == "full_time":
        if as_home:
            attack = team_matches["FTHG"].mean()
            defense = team_matches["FTAG"].mean()
        else:
            attack = team_matches["FTAG"].mean()
            defense = team_matches["FTHG"].mean()
    else:
        if as_home:
            attack = team_matches["HTHG"].mean()
            defense = team_matches["HTAG"].mean()
        else:
            attack = team_matches["HTAG"].mean()
            defense = team_matches["HTHG"].mean()

    return {
        "sample": sample,
        "attack": attack,
        "defense": defense,
    }


def team_corners_features(
    history: pd.DataFrame,
    team: str,
    as_home: bool,
) -> dict:
    """計算該隊最近 MAX_HISTORY 場的取得及被取得全場角球。"""
    if as_home:
        team_matches = history[history["HomeTeam"] == team].tail(MAX_HISTORY)
    else:
        team_matches = history[history["AwayTeam"] == team].tail(MAX_HISTORY)

    sample = len(team_matches)

    if sample < MIN_HISTORY:
        return {
            "sample": sample,
            "corners_for": np.nan,
            "corners_against": np.nan,
        }

    if as_home:
        corners_for = team_matches["HC"].mean()
        corners_against = team_matches["AC"].mean()
    else:
        corners_for = team_matches["AC"].mean()
        corners_against = team_matches["HC"].mean()

    if pd.isna(corners_for) or pd.isna(corners_against):
        return {
            "sample": sample,
            "corners_for": np.nan,
            "corners_against": np.nan,
        }

    return {
        "sample": sample,
        "corners_for": corners_for,
        "corners_against": corners_against,
    }


# ---------------------------------------------------------------
# 預測模型
# ---------------------------------------------------------------

def predict_goals(
    history: pd.DataFrame,
    home_team: str,
    away_team: str,
    line: float,
    period: str,
) -> dict:
    """
    period = full_time 或 half_time
    使用主客場攻防調整 Poisson 模型。
    """
    if period == "full_time":
        target_column = "TotalGoals"
        market_name = "全場入球大小"
    else:
        target_column = "HTTotalGoals"
        market_name = "半場入球大小"

    valid_history = history[history["HTGoalsDataComplete"] == True]

    if period == "half_time" and valid_history.empty:
        return {
            "status": "資料不足",
            "reason": "沒有可用的上半場入球資料",
        }

    if period == "half_time":
        league_mean = valid_history[target_column].mean() / 2.0
    else:
        league_mean = history[target_column].mean() / 2.0

    if pd.isna(league_mean) or league_mean <= 0:
        return {
            "status": "資料不足",
            "reason": "聯賽平均入球資料不足",
        }

    home_features = team_goals_features(
        history, home_team, True, period
    )
    away_features = team_goals_features(
        history, away_team, False, period
    )

    if (
        home_features["sample"] < MIN_HISTORY
        or away_features["sample"] < MIN_HISTORY
    ):
        return {
            "status": "資料不足",
            "reason": "任一隊近況樣本少於 8 場",
        }

    lam_home = (
        league_mean
        * (home_features["attack"] / league_mean)
        * (away_features["defense"] / league_mean)
    )
    lam_away = (
        league_mean
        * (away_features["attack"] / league_mean)
        * (home_features["defense"] / league_mean)
    )

    lam_home = float(np.clip(lam_home, 0.05, 4.5))
    lam_away = float(np.clip(lam_away, 0.05, 4.5))

    over_probability = goals_over_probability(
        lam_home, lam_away, line
    )

    return {
        "status": "有概率、無價格",
        "market": market_name,
        "line": line,
        "home_expected": lam_home,
        "away_expected": lam_away,
        "total_expected": lam_home + lam_away,
        "over_probability": over_probability,
        "under_probability": 1.0 - over_probability,
        "home_sample": home_features["sample"],
        "away_sample": away_features["sample"],
    }


def predict_corners(
    history: pd.DataFrame,
    home_team: str,
    away_team: str,
    line: float,
    period: str,
) -> dict:
    """
    period = full_time 或 half_time
    半場角球目前沒有可靠資料來源，因此不輸出假預測。
    """
    if period == "half_time":
        return {
            "status": "資料不足",
            "reason": "暫無上半場角球資料來源；不能由全場角球除二推算",
        }

    league_mean_corners = history["TotalCorners"].mean() / 2.0

    if pd.isna(league_mean_corners) or league_mean_corners <= 0:
        return {
            "status": "資料不足",
            "reason": "聯賽平均角球資料不足",
        }

    home_features = team_corners_features(history, home_team, True)
    away_features = team_corners_features(history, away_team, False)

    if (
        home_features["sample"] < MIN_HISTORY
        or away_features["sample"] < MIN_HISTORY
        or pd.isna(home_features["corners_for"])
        or pd.isna(away_features["corners_for"])
    ):
        return {
            "status": "資料不足",
            "reason": "任一隊角球樣本少於 8 場或角球資料缺失",
        }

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
        line,
    )

    return {
        "status": "有概率、無價格",
        "market": "全場角球大小",
        "line": line,
        "home_expected": lam_home_corners,
        "away_expected": lam_away_corners,
        "total_expected": lam_home_corners + lam_away_corners,
        "over_probability": over_probability,
        "under_probability": 1.0 - over_probability,
        "home_sample": home_features["sample"],
        "away_sample": away_features["sample"],
    }


def predict_match(
    history: pd.DataFrame,
    home_team: str,
    away_team: str,
    market_key: str,
    line: float,
) -> dict:
    if market_key == "full_time_goals":
        return predict_goals(
            history, home_team, away_team, line, "full_time"
        )

    if market_key == "half_time_goals":
        return predict_goals(
            history, home_team, away_team, line, "half_time"
        )

    if market_key == "full_time_corners":
        return predict_corners(
            history, home_team, away_team, line, "full_time"
        )

    if market_key == "half_time_corners":
        return predict_corners(
            history, home_team, away_team, line, "half_time"
        )

    return {
        "status": "資料不足",
        "reason": "未支援的市場",
    }


# ---------------------------------------------------------------
# 時間順序回測
# ---------------------------------------------------------------

def walk_forward_backtest(
    df: pd.DataFrame,
    market_key: str,
    line: float,
) -> pd.DataFrame:
    """
    每場比賽只使用較早日期的已完場資料。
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
            market_key,
            line,
        )

        if prediction["status"] != "有概率、無價格":
            continue

        if market_key == "full_time_goals":
            actual_total = match["TotalGoals"]
        elif market_key == "half_time_goals":
            actual_total = match["HTTotalGoals"]
        elif market_key == "full_time_corners":
            actual_total = match["TotalCorners"]
        else:
            continue

        actual_over = int(actual_total > line)
        model_over = prediction["over_probability"]
        brier_over = (model_over - actual_over) ** 2

        records.append(
            {
                "Date": match["Date"],
                "Season": match["Season"],
                "HomeTeam": match["HomeTeam"],
                "AwayTeam": match["AwayTeam"],
                "Line": line,
                "ActualTotal": actual_total,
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


def calibration_table(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()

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
        calibration["ActualOverRate"]
        - calibration["AverageModelOver"]
    )
    return calibration


# ---------------------------------------------------------------
# 介面
# ---------------------------------------------------------------

st.title("英超入球及角球賽前分析")
st.caption(
    f"模型版本：{APP_VERSION}｜資料來源：Football-Data.co.uk 公開 CSV｜"
    "半場角球暫無上半場角球資料來源，程式不會以全場角球除二代替。"
)

df = load_football_data()

if df.empty:
    st.error(
        "未能載入任何英超歷史資料。請檢查網絡連線，或確認 Football-Data.co.uk 的 CSV 下載連結及欄位。"
    )
    st.stop()

latest_match_date = df["Date"].max()
st.info(
    f"已載入 {len(df):,} 場英超紀錄；最新已完場比賽日期："
    f"{latest_match_date.strftime('%Y-%m-%d')}。"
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
            [
                "全場入球大小",
                "半場入球大小",
                "全場角球大小",
                "半場角球大小",
            ],
        )

    if market == "全場入球大小":
        market_key = "full_time_goals"
        available_lines = GOAL_LINES
    elif market == "半場入球大小":
        market_key = "half_time_goals"
        available_lines = HT_GOAL_LINES
    elif market == "全場角球大小":
        market_key = "full_time_corners"
        available_lines = CORNER_LINES
    else:
        market_key = "half_time_corners"
        available_lines = HT_CORNER_LINES

    line = st.selectbox(
        "中位數／盤線",
        available_lines,
        format_func=lambda x: f"{x}",
    )

    col_odds_over, col_odds_under = st.columns(2)
    with col_odds_over:
        odds_over = st.number_input(
            "大盤十進制賠率（可留空）",
            min_value=1.01,
            max_value=100.0,
            value=None,
            step=0.01,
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
        prediction = predict_match(
            df,
            home_team,
            away_team,
            market_key,
            line,
        )

        if prediction["status"] != "有概率、無價格":
            st.error(
                f"資料不足，不輸出預測。原因：{prediction.get('reason', '未提供')}"
            )
        else:
            st.success(
                "已產生概率估計；如未填寫已核實賠率，這不是投注價值判斷。"
            )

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

            if market_key in ["full_time_goals", "half_time_goals"]:
                st.markdown("#### 入球解讀")
                st.write(
                    "主隊預期入球與客隊預期入球相加為預期總入球。"
                    "大盤概率由主、客隊入球獨立 Poisson 分布計算。"
                )
            else:
                st.markdown("#### 角球解讀")
                st.write(
                    "全場角球模型使用主隊取得角球、客隊被取得角球，"
                    "以及客隊取得角球、主隊被取得角球作雙向調整；"
                    "總角球以負二項式分散參數 1.25 估計。"
                )

            st.markdown("#### 投注價值")

            if odds_over:
                ev_over = expected_value(
                    prediction["over_probability"], odds_over
                )
                st.metric(
                    "大盤期望回報（每 1 單位）",
                    f"{ev_over:+.3f}",
                    delta="有價值" if ev_over > 0 else "無價值",
                )
            else:
                st.info("未填寫大盤賠率：只顯示概率，不判斷投注價值。")

            if odds_under:
                ev_under = expected_value(
                    prediction["under_probability"], odds_under
                )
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
        "每場只使用該場開賽前已完場的歷史資料；沒有足夠樣本或資料缺失的場次會被剔除。"
    )

    col_market, col_line, col_season = st.columns(3)

    with col_market:
        backtest_market = st.selectbox(
            "回測市場",
            [
                "全場入球大小",
                "半場入球大小",
                "全場角球大小",
                "半場角球大小",
            ],
            key="backtest_market",
        )

    if backtest_market == "全場入球大小":
        backtest_market_key = "full_time_goals"
        backtest_lines = GOAL_LINES
    elif backtest_market == "半場入球大小":
        backtest_market_key = "half_time_goals"
        backtest_lines = HT_GOAL_LINES
    elif backtest_market == "全場角球大小":
        backtest_market_key = "full_time_corners"
        backtest_lines = CORNER_LINES
    else:
        backtest_market_key = "half_time_corners"
        backtest_lines = HT_CORNER_LINES

    with col_line:
        backtest_line = st.selectbox(
            "回測盤線",
            backtest_lines,
            key="backtest_line",
            format_func=lambda x: f"{x}",
        )

    with col_season:
        selected_season = st.selectbox(
            "賽季",
            ["全部賽季"] + sorted(df["Season"].unique(), reverse=True),
            key="backtest_season",
        )

    if st.button("執行回測", type="primary", key="run_backtest"):
        with st.spinner("正在按時間順序回測…"):
            results = walk_forward_backtest(
                df,
                backtest_market_key,
                backtest_line,
            )

        if results.empty:
            st.warning(
                "沒有符合最低樣本要求的回測場次，或該市場暫無可用資料來源。"
            )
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
                            "Line", "ActualTotal", "ActualOver",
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
                    file_name=f"backtest_{backtest_market_key}_{backtest_line}.csv",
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
            HalfTimeGoalsComplete=("HTGoalsDataComplete", "sum"),
            CornersComplete=("CornersDataComplete", "sum"),
            HalfTimeCornersComplete=("HTCornersDataComplete", "sum"),
        )
        .reset_index()
    )
    st.dataframe(quality, use_container_width=True)

    st.markdown("#### 資料來源及限制")
    st.write(
        "全場入球、半場入球及全場角球來自 Football-Data.co.uk 英超 CSV。"
        "半場入球使用 HTHG 及 HTAG；全場角球使用 HC 及 AC。"
    )
    st.write(
        "半場角球目前沒有可靠的上半場角球資料來源。"
        "程式不會把全場角球除以二當作半場角球，因此該市場暫不輸出預測。"
    )
    st.write(
        "模型限制：未使用 xG、傷停、正選、賽程密度、裁判及即場資料；"
        "角球模型亦未按對手踢法、比賽情境及近期戰術變化作細緻調整。"
    )

st.divider()
st.caption(
    "本程式提供統計分析及概率估計，不構成投資、投注或財務建議；"
    "沒有已核實賠率時，不輸出投注價值判斷。"
)
