import pickle
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_PATH = BASE_DIR / "artifacts" / "rec_artifacts.pkl"


def load_artifacts(artifacts_path: Path = ARTIFACTS_PATH) -> dict:
    if not artifacts_path.exists():
        raise FileNotFoundError(
            f"找不到 {artifacts_path}，請先執行 `python preprocess.py` 產生模型與特徵檔。"
        )
    with open(artifacts_path, "rb") as f:
        return pickle.load(f)


def search_games(
    items_df: pd.DataFrame,
    genre: str = "全部",
    keyword: str = "",
    limit: int = 24,
) -> pd.DataFrame:
    df = items_df.copy()

    if genre and genre != "全部":
        if genre in df.columns:
            df = df[df[genre] == 1]
        else:
            df = df[df["genres"].str.contains(genre, case=False, na=False)]

    if keyword and keyword.strip():
        kw = keyword.strip()
        df = df[df["title"].str.contains(kw, case=False, na=False)]

    df = df.sort_values(by=["rating_count", "avg_rating"], ascending=[False, False])
    return df.head(limit).reset_index(drop=True)


def _min_max_normalize(scores: pd.Series) -> pd.Series:
    if scores.empty:
        return scores
    min_val = scores.min()
    max_val = scores.max()
    if max_val - min_val < 1e-9:
        return pd.Series(0.0, index=scores.index)
    return (scores - min_val) / (max_val - min_val)


def recommend_games(
    artifacts: dict,
    user_id: int | None = None,
    extra_ratings: dict[int, float] | None = None,
    selected_genres: list[str] | None = None,
    mode: str = "Hybrid",
    cf_weight: float = 0.7,
    top_n: int = 6,
    exclude_seen: bool = True,
) -> pd.DataFrame:
    """
    產生個人化遊戲推薦清單
    mode: "Hybrid" (混合推薦) | "CF" (協同過濾) | "Content" (類型內容推薦)
    extra_ratings: 玩家在網頁上即時點讚/評分的 {item_id: rating}
    selected_genres: 新玩家或冷啟動時勾選的偏好類型
    """
    items_df: pd.DataFrame = artifacts["items_df"].copy()
    cf_sim_df: pd.DataFrame = artifacts["cf_sim_df"]
    content_sim_df: pd.DataFrame = artifacts["content_sim_df"]
    user_history: dict = artifacts["user_history"]
    genre_cols: list[str] = artifacts["genre_cols"]

    extra_ratings = extra_ratings or {}
    selected_genres = selected_genres or []

    combined_ratings: dict[int, float] = {}
    if user_id is not None and user_id in user_history:
        for iid, r in user_history[user_id]:
            combined_ratings[int(iid)] = float(r)

    for iid, r in extra_ratings.items():
        combined_ratings[int(iid)] = float(r)

    item_lookup = items_df.set_index("item_id")
    all_item_ids = items_df["item_id"].tolist()

    positive_items = {iid: r for iid, r in combined_ratings.items() if r >= 3.5}
    if not positive_items and combined_ratings:
        max_r = max(combined_ratings.values())
        positive_items = {iid: r for iid, r in combined_ratings.items() if r >= max_r}

    # 1. 協同過濾分數（CF Score）
    cf_scores = pd.Series(0.0, index=all_item_ids, dtype=float)
    cf_reasons: dict[int, str] = {}

    if combined_ratings:
        sim_weighted_sum = pd.Series(0.0, index=all_item_ids, dtype=float)
        sim_abs_sum = pd.Series(0.0, index=all_item_ids, dtype=float)
        best_anchor_for_item: dict[int, tuple[float, int]] = {}

        for rated_iid, r in combined_ratings.items():
            if rated_iid not in cf_sim_df.columns:
                continue
            weight = r - 3.0
            sims = cf_sim_df[rated_iid].reindex(all_item_ids).fillna(0.0)

            sim_weighted_sum += sims * weight
            sim_abs_sum += sims.abs()

            if weight > 0:
                for cand_iid, s_val in sims.items():
                    contrib = s_val * weight
                    prev = best_anchor_for_item.get(cand_iid, (-1.0, -1))
                    if contrib > prev[0]:
                        best_anchor_for_item[cand_iid] = (contrib, rated_iid)

        valid_mask = sim_abs_sum > 1e-9
        cf_scores.loc[valid_mask] = sim_weighted_sum.loc[valid_mask] / sim_abs_sum.loc[valid_mask]

        for cand_iid, (_, anchor_iid) in best_anchor_for_item.items():
            if anchor_iid in item_lookup.index:
                cf_reasons[cand_iid] = f"因你喜歡《{item_lookup.loc[anchor_iid, 'title']}》"

    # 2. 內容相似度分數（Content Score：基於遊戲類型）
    content_scores = pd.Series(0.0, index=all_item_ids, dtype=float)
    content_reasons: dict[int, str] = {}

    if positive_items:
        pos_ids = [iid for iid in positive_items if iid in content_sim_df.columns]
        if pos_ids:
            weights = np.array([max(0.5, positive_items[iid] - 2.5) for iid in pos_ids], dtype=float)
            weights = weights / weights.sum()
            sub_sim = content_sim_df[pos_ids].reindex(all_item_ids).fillna(0.0).to_numpy()
            content_scores = pd.Series(sub_sim @ weights, index=all_item_ids, dtype=float)

            for idx, cand_iid in enumerate(all_item_ids):
                best_pos_idx = int(np.argmax(sub_sim[idx]))
                anchor_iid = pos_ids[best_pos_idx]
                if sub_sim[idx, best_pos_idx] > 0 and anchor_iid in item_lookup.index:
                    content_reasons[cand_iid] = f"類型與《{item_lookup.loc[anchor_iid, 'title']}》相近"

    elif selected_genres:
        valid_genres = [g for g in selected_genres if g in genre_cols]
        if valid_genres:
            user_genre_vec = np.zeros(len(genre_cols), dtype=float)
            for g in valid_genres:
                user_genre_vec[genre_cols.index(g)] = 1.0
            item_genre_mat = items_df.set_index("item_id").loc[all_item_ids, genre_cols].to_numpy(dtype=float)

            item_norms = np.linalg.norm(item_genre_mat, axis=1)
            user_norm = np.linalg.norm(user_genre_vec)
            denom = item_norms * user_norm
            sims = np.divide(
                item_genre_mat @ user_genre_vec,
                denom,
                out=np.zeros_like(denom),
                where=denom > 1e-9,
            )
            content_scores = pd.Series(sims, index=all_item_ids, dtype=float)
            for cand_iid in all_item_ids:
                if content_scores.loc[cand_iid] > 0:
                    content_reasons[cand_iid] = f"符合你偏好的類型：{', '.join(valid_genres)}"

    # 3. 正規化並依模式計算最終分數
    cf_norm = _min_max_normalize(cf_scores)
    content_norm = _min_max_normalize(content_scores)
    pop_norm = _min_max_normalize(items_df.set_index("item_id").loc[all_item_ids, "rating_count"])

    content_weight = 1.0 - cf_weight

    if mode == "CF":
        final_scores = cf_norm + 0.05 * pop_norm if combined_ratings else pop_norm
    elif mode == "Content":
        final_scores = content_norm + 0.05 * pop_norm if (positive_items or selected_genres) else pop_norm
    else:
        if combined_ratings:
            final_scores = cf_weight * cf_norm + content_weight * content_norm + 0.05 * pop_norm
        elif selected_genres:
            final_scores = 0.85 * content_norm + 0.15 * pop_norm
        else:
            final_scores = pop_norm

    seen_ids = set(combined_ratings.keys()) if exclude_seen else set()
    candidates = [iid for iid in all_item_ids if iid not in seen_ids]
    ranked_ids = sorted(candidates, key=lambda iid: float(final_scores.loc[iid]), reverse=True)[:top_n]

    max_final = max([float(final_scores.loc[iid]) for iid in ranked_ids], default=1.0)
    if max_final < 1e-9:
        max_final = 1.0

    rows = []
    for iid in ranked_ids:
        info = item_lookup.loc[iid]
        raw_score = float(final_scores.loc[iid])
        match_pct = int(np.clip(round((raw_score / max_final) * 95), 55, 99))

        if mode == "CF":
            reason = cf_reasons.get(iid, "依據全站熱門與玩家遊玩趨勢推薦")
        elif mode == "Content":
            reason = content_reasons.get(iid, "依據全站熱門與玩家遊玩趨勢推薦")
        else:
            reason = cf_reasons.get(iid) or content_reasons.get(iid) or "綜合群體偏好與熱門度推薦"

        rows.append({
            "item_id": int(iid),
            "title": info["title"],
            "genres": info["genres"],
            "avg_rating": round(float(info["avg_rating"]), 2),
            "rating_count": int(info["rating_count"]),
            "score": round(raw_score, 4),
            "match_pct": match_pct,
            "reason": reason,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    art = load_artifacts()
    sample_uid = art["user_ids"][0]
    print(f"測試既有玩家 User {sample_uid} 的遊戲混合推薦 Top-5：")
    print(recommend_games(art, user_id=sample_uid, mode="Hybrid", top_n=5)[["title", "genres", "match_pct", "reason"]])