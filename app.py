import pandas as pd
import streamlit as st

from recommender import load_artifacts, recommend_games, search_games

st.set_page_config(
    page_title="Steam 遊戲個人化混合推薦系統",
    page_icon="🎮",
    layout="wide",
)


@st.cache_resource
def get_cached_artifacts():
    return load_artifacts()


def init_session_state():
    if "user_interactions" not in st.session_state:
        st.session_state.user_interactions = {}
    if "favorites" not in st.session_state:
        st.session_state.favorites = set()
    if "last_action_msg" not in st.session_state:
        st.session_state.last_action_msg = ""


def record_rating(profile_key: str, item_id: int, title: str, rating: float, label: str = ""):
    st.session_state.user_interactions.setdefault(profile_key, {})
    st.session_state.user_interactions[profile_key][int(item_id)] = float(rating)
    if rating >= 4.0:
        st.session_state.favorites.add(int(item_id))
    action_text = label or f"評分 {rating:g} 星"
    st.session_state.last_action_msg = f"已對《{title}》進行「{action_text}」，推薦清單已即時更新！"


def main():
    init_session_state()

    try:
        artifacts = get_cached_artifacts()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    items_df: pd.DataFrame = artifacts["items_df"]
    user_ids: list[int] = artifacts["user_ids"]
    user_history: dict = artifacts["user_history"]
    genre_cols: list[str] = artifacts["genre_cols"]
    metrics: dict = artifacts["metrics"]

    item_lookup = items_df.set_index("item_id")

    # ---------------- 左側控制面板 ----------------
    with st.sidebar:
        st.header("🎛️ 推薦控制面板")

        mode_choice = st.radio(
            "玩家模式",
            options=["既有玩家", "新玩家 / 自選類型"],
            index=0,
        )

        selected_user_id: int | None = None
        selected_genres: list[str] = []

        if mode_choice == "既有玩家":
            selected_user_id = st.selectbox(
                "選擇測試玩家 ID",
                options=user_ids,
                index=0,
            )
            profile_key = f"user_{selected_user_id}"
        else:
            profile_key = "new_player"
            default_g = [g for g in ["RPG", "Action"] if g in genre_cols] or genre_cols[:2]
            selected_genres = st.multiselect(
                "勾選感興趣的遊戲類型（可選多項）",
                options=genre_cols,
                default=default_g,
            )

        st.divider()

        algo_label_map = {
            "Hybrid 混合推薦（CF + 類型）": "Hybrid",
            "Item-Based 協同過濾（CF）": "CF",
            "Content-Based 類型推薦": "Content",
        }
        algo_label = st.selectbox("推薦演算法", options=list(algo_label_map.keys()), index=0)
        algo_mode = algo_label_map[algo_label]

        cf_weight = 0.7
        if algo_mode == "Hybrid":
            cf_weight = st.slider(
                "協同過濾權重（其餘為類型相似度）",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.1,
            )

        top_n = st.slider("顯示推薦遊戲數量", min_value=3, max_value=12, value=6, step=3)

        if st.button("🔄 清除本次互動紀錄", use_container_width=True):
            st.session_state.user_interactions[profile_key] = {}
            st.session_state.last_action_msg = "已清除本次新增的點讚與評分紀錄。"
            st.rerun()

    extra_ratings: dict[int, float] = st.session_state.user_interactions.get(profile_key, {})

    # ---------------- 主畫面標題與狀態列 ----------------
    st.title("🎮 Steam 遊戲個人化混合推薦系統")
    status_user = f"既有玩家（User #{selected_user_id}）" if selected_user_id is not None else "新玩家模式"
    st.caption(f"目前檢視：{status_user} ｜ 演算法：{algo_label} ｜ 本次新增互動：{len(extra_ratings)} 筆")

    if st.session_state.last_action_msg:
        st.success(st.session_state.last_action_msg)

    # ---------------- 區塊一：目前偏好狀態 ----------------
    with st.expander("📌 查看目前偏好紀錄（過往高分/常玩 ＋ 本次點讚/評分）", expanded=True):
        col_hist, col_live = st.columns(2)

        with col_hist:
            st.markdown("**過往高分遊戲（訓練集）**")
            if selected_user_id is not None and selected_user_id in user_history:
                high_rated = [(iid, r) for iid, r in user_history[selected_user_id] if r >= 3.5][:6]
                if high_rated:
                    for iid, r in high_rated:
                        if iid in item_lookup.index:
                            row = item_lookup.loc[iid]
                            st.write(f"• **{row['title']}**（{row['genres']}）— `{r:.2f} ★`")
                else:
                    st.write("此玩家過往尚無高分紀錄。")
            else:
                st.write("新玩家無過往紀錄；可透過下方搜尋點讚或左側勾選類型建立偏好。")

        with col_live:
            st.markdown("**本次在網頁上的互動紀錄**")
            if extra_ratings:
                for iid, r in list(extra_ratings.items())[::-1]:
                    if iid in item_lookup.index:
                        row = item_lookup.loc[iid]
                        st.write(f"• **{row['title']}**（{row['genres']}）— `{r:g} ★`")
            else:
                st.write("尚未在下方搜尋區進行點讚或評分。")

    st.divider()

    # ---------------- 區塊二：核心推薦結果（主要卡片網格） ----------------
    st.subheader(f"✨ 為你推薦 Top-{top_n}")
    rec_df = recommend_games(
        artifacts=artifacts,
        user_id=selected_user_id,
        extra_ratings=extra_ratings,
        selected_genres=selected_genres,
        mode=algo_mode,
        cf_weight=cf_weight,
        top_n=top_n,
        exclude_seen=True,
    )

    if rec_df.empty:
        st.info("目前沒有可推薦的遊戲。")
    else:
        cols_per_row = 3
        for start_idx in range(0, len(rec_df), cols_per_row):
            row_cols = st.columns(cols_per_row)
            batch = rec_df.iloc[start_idx : start_idx + cols_per_row]
            for col, (_, game) in zip(row_cols, batch.iterrows()):
                with col:
                    with st.container(border=True):
                        st.markdown(f"### {game['title']}")
                        st.write(f"**類型：** {game['genres']}")
                        st.write(f"**契合度：** `{game['match_pct']}%` ｜ **平均分：** `{game['avg_rating']} ★`（{game['rating_count']} 人互動）")
                        st.caption(f"💡 推薦理由：{game['reason']}")

                        fav_key = f"fav_{profile_key}_{game['item_id']}_{start_idx}"
                        is_fav = int(game["item_id"]) in st.session_state.favorites
                        btn_label = "💖 已收藏 / 喜歡" if is_fav else "👍 喜歡 / 加入收藏"
                        if st.button(btn_label, key=fav_key, use_container_width=True):
                            record_rating(
                                profile_key=profile_key,
                                item_id=int(game["item_id"]),
                                title=game["title"],
                                rating=5.0,
                                label="喜歡 / 收藏（5星）",
                            )
                            st.rerun()

    st.divider()

    # ---------------- 區塊三：遊戲探索、分類搜尋與即時點讚/評分 ----------------
    st.subheader("🔎 遊戲探索、分類搜尋與即時評分")
    search_col1, search_col2 = st.columns([1, 2])
    with search_col1:
        selected_search_genre = st.selectbox(
            "依遊戲類型篩選",
            options=["全部"] + genre_cols,
            index=0,
        )
    with search_col2:
        search_keyword = st.text_input(
            "依遊戲名稱關鍵字搜尋",
            placeholder="例如：Dota、Skyrim、Portal、Counter-Strike...",
        )

    search_results = search_games(
        items_df=items_df,
        genre=selected_search_genre,
        keyword=search_keyword,
        limit=9,
    )

    if search_results.empty:
        st.warning("找不到符合條件的遊戲，請嘗試更換類型或關鍵字。")
    else:
        for start_idx in range(0, len(search_results), 3):
            s_cols = st.columns(3)
            s_batch = search_results.iloc[start_idx : start_idx + 3]
            for col, (_, g_row) in zip(s_cols, s_batch.iterrows()):
                gid = int(g_row["item_id"])
                current_r = extra_ratings.get(gid)
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{g_row['title']}**")
                        st.caption(f"類型：{g_row['genres']}｜均分：{g_row['avg_rating']} ★")
                        if current_r is not None:
                            st.write(f"目前已給分：`{current_r:g} ★`")

                        c_like, c_rate = st.columns([1, 2])
                        with c_like:
                            if st.button("👍 點讚", key=f"like_{profile_key}_{gid}", use_container_width=True):
                                record_rating(profile_key, gid, g_row["title"], 5.0, label="點讚（5星）")
                                st.rerun()
                        with c_rate:
                            score_choice = st.selectbox(
                                "評分",
                                options=[0, 1, 2, 3, 4, 5],
                                format_func=lambda x: "選擇星等..." if x == 0 else f"{x} 星",
                                key=f"rate_sel_{profile_key}_{gid}",
                                label_visibility="collapsed",
                            )
                            if score_choice != 0 and st.button(
                                "送出評分", key=f"rate_btn_{profile_key}_{gid}", use_container_width=True
                            ):
                                record_rating(
                                    profile_key,
                                    gid,
                                    g_row["title"],
                                    float(score_choice),
                                    label=f"評分 {score_choice} 星",
                                )
                                st.rerun()

    # ---------------- 區塊四：模型評估與系統說明 ----------------
    with st.expander("📊 模型評估指標與混合推薦原理（報告/展示參考）", expanded=False):
        m1, m2, m3 = st.columns(3)
        m1.metric("測試集 RMSE（越低越準）", metrics.get("rmse", "N/A"))
        m2.metric("測試集 Precision@6", metrics.get("precision_at_6", "N/A"))
        m3.metric("遊戲總數 / 玩家數", f"{len(items_df)} 款 / {len(user_ids)} 位")
        st.markdown(
            """
            - **資料轉換**：將 `steam-200k.csv` 的 `purchase` 與 `play` 時數轉換為 `1.0 ~ 5.0` 隱式偏好分數，並依遊戲名稱關鍵字建立類型標籤。
            - **協同過濾（CF）**：以玩家評分中心化向量計算遊戲餘弦相似度，挖掘群體遊玩關聯。
            - **基於內容與混合推薦（Hybrid）**：結合遊戲類型相似度與協同過濾分數加權排序，支援新玩家冷啟動與即時點讚/評分動態更新。
            """
        )


if __name__ == "__main__":
    main()