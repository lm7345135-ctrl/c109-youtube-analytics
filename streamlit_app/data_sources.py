import io
import json
import os
import re
from typing import Any

import pandas as pd
import requests

SOURCE_MODES = [
    "YouTube チャンネル URL（複数動画）",
    "YouTube 検索キーワード（ヒット動画群）",
    "X (旧Twitter) 検索キーワード（拡張機能 DOM / 蓄積）",
    "X (旧Twitter) 特定アカウント（拡張機能 DOM / 蓄積）",
]


def _extract_channel_query(channel_input: str) -> str:
    s = channel_input.strip()
    m = re.search(r"youtube\.com/(?:channel/|@|c/)([^/?#]+)", s)
    return m.group(1) if m else s


def fetch_youtube_comments_with_replies(
    mode: str,
    query_or_url: str,
    api_key: str,
    max_videos: int = 3,
    max_comments_per_video: int = 25,
) -> tuple[pd.DataFrame, str]:
    """
    YouTube Data API v3（無料クォータ内）で、
    チャンネルURL（複数動画）または検索キーワード（ヒット動画群）から
    親コメント＋返信コメント（いいね上位3件）を直接取得する。
    """
    if not api_key.strip():
        return pd.DataFrame(), "YouTube API キーが未入力です。"

    video_ids: list[tuple[str, str]] = []
    if "チャンネル" in mode:
        ch_q = _extract_channel_query(query_or_url)
        ch_id = ch_q if ch_q.startswith("UC") else None
        if not ch_id:
            r = requests.get(
                "https://www.googleapis.com/youtube/v3/search",
                params={"part": "snippet", "q": ch_q, "type": "channel", "maxResults": 1, "key": api_key},
                timeout=15,
            )
            r.raise_for_status()
            items = r.json().get("items", [])
            if not items:
                return pd.DataFrame(), f"チャンネルが見つかりませんでした: {query_or_url}"
            ch_id = items[0]["id"]["channelId"]

        r_vid = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={
                "part": "snippet",
                "channelId": ch_id,
                "type": "video",
                "order": "date",
                "maxResults": max_videos,
                "key": api_key,
            },
            timeout=15,
        )
        r_vid.raise_for_status()
        for it in r_vid.json().get("items", []):
            video_ids.append((it["id"]["videoId"], it["snippet"]["title"], it["snippet"].get("channelTitle", "")))
    else:
        r_vid = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={
                "part": "snippet",
                "q": query_or_url.strip(),
                "type": "video",
                "order": "relevance",
                "maxResults": max_videos,
                "key": api_key,
            },
            timeout=15,
        )
        r_vid.raise_for_status()
        for it in r_vid.json().get("items", []):
            video_ids.append((it["id"]["videoId"], it["snippet"]["title"], it["snippet"].get("channelTitle", "")))

    rows = []
    for vid, vtitle, vchannel in video_ids:
        r_cm = requests.get(
            "https://www.googleapis.com/youtube/v3/commentThreads",
            params={
                "part": "snippet,replies",
                "videoId": vid,
                "order": "relevance",
                "maxResults": max_comments_per_video,
                "textFormat": "plainText",
                "key": api_key,
            },
            timeout=15,
        )
        if r_cm.status_code != 200:
            continue
        for item in r_cm.json().get("items", []):
            top = item["snippet"]["topLevelComment"]
            sn = top["snippet"]
            replies_raw = item.get("replies", {}).get("comments", [])
            parsed_replies = [
                {
                    "author": rep["snippet"].get("authorDisplayName", "anon"),
                    "like_count": int(rep["snippet"].get("likeCount", 0) or 0),
                    "text": rep["snippet"].get("textDisplay", ""),
                }
                for rep in replies_raw
            ]
            parsed_replies = sorted(parsed_replies, key=lambda x: x["like_count"], reverse=True)[:3]

            rows.append(
                {
                    "comment_id": top["id"],
                    "platform": "youtube",
                    "source_title": vtitle,
                        "channel_title": vchannel,
                        "video_id": vid,
                        "video_url": f"https://www.youtube.com/watch?v={vid}",
                        "published_at": sn.get("publishedAt", ""),
                    "text": sn.get("textDisplay", ""),
                    "like_count": int(sn.get("likeCount", 0) or 0),
                    "reply_count": int(item["snippet"].get("totalReplyCount", len(parsed_replies)) or 0),
                    "top_replies": json.dumps(parsed_replies, ensure_ascii=False),
                    "language": "ja",
                }
            )

    if not rows:
        return pd.DataFrame(), "コメントを取得できませんでした（コメント無効動画またはクォータ制限の可能性）。"
    return pd.DataFrame(rows), f"YouTube Data API v3 実データ取得成功（{len(video_ids)} 動画 / {len(rows)} 件）"


def parse_x_dom_upload(file_bytes: bytes, filename: str, mode: str) -> tuple[pd.DataFrame, str]:
    """
    Step 1 ブラウザ拡張機能（ローカル DOM 抽出）で保存した JSON / CSV を
    共通分析スキーマ（text, like_count, reply_count, top_replies）へ正規化する。
    """
    low_name = filename.lower()
    records: list[dict[str, Any]] = []

    if low_name.endswith(".json") or low_name.endswith(".jsonl"):
        text_body = file_bytes.decode("utf-8-sig", errors="replace").strip()
        if low_name.endswith(".jsonl"):
            records = [json.loads(line) for line in text_body.splitlines() if line.strip()]
        else:
            raw = json.loads(text_body)
            if isinstance(raw, list):
                records = [r for r in raw if isinstance(r, dict)]
            elif isinstance(raw, dict):
                for key in ("tweets", "posts", "items", "data", "records"):
                    if key in raw and isinstance(raw[key], list):
                        records = [r for r in raw[key] if isinstance(r, dict)]
                        break
    elif low_name.endswith(".csv"):
        df_raw = pd.read_csv(io.BytesIO(file_bytes))
        records = df_raw.to_dict(orient="records")
    else:
        return pd.DataFrame(), "対応形式は .json / .jsonl / .csv です。"

    rows = []
    for idx, rec in enumerate(records):
        text = str(
            rec.get("text")
            or rec.get("full_text")
            or rec.get("content")
            or rec.get("tweet_text")
            or rec.get("body")
            or ""
        ).strip()
        if not text:
            continue
        likes = int(float(rec.get("like_count") or rec.get("likes") or rec.get("favorite_count") or 0))
        replies = int(float(rec.get("reply_count") or rec.get("replies") or 0))
        top_rep = rec.get("top_replies") or rec.get("replies_list") or []
        if isinstance(top_rep, list):
            top_rep_sorted = sorted(
                [r for r in top_rep if isinstance(r, dict)],
                key=lambda x: int(x.get("like_count", 0) or 0),
                reverse=True,
            )[:3]
            top_rep = json.dumps(top_rep_sorted, ensure_ascii=False)
        elif not isinstance(top_rep, str):
            top_rep = "[]"

        rows.append(
            {
                "comment_id": str(rec.get("tweet_id") or rec.get("id") or f"X_{idx:04d}"),
                "platform": "x",
                "source_title": str(rec.get("account") or rec.get("author") or mode),
                "text": text,
                "like_count": likes,
                "reply_count": replies,
                "top_replies": top_rep,
                "language": str(rec.get("language") or "ja"),
            }
        )

    if not rows:
        return pd.DataFrame(), "ファイル内に有効な投稿テキストが見つかりませんでした。"
    return pd.DataFrame(rows), f"X 拡張機能 DOM 抽出データ読込成功（{filename} / {len(rows)} 件）"


def call_cloud_run_fast_path(
    service_url: str,
    id_token: str,
    mode: str,
    target_query: str,
) -> tuple[dict[str, Any] | None, str]:
    """Cloud Run Fast Path API へ 4 種モードの即時解析リクエストを送信"""
    headers = {"Authorization": f"Bearer {id_token}"} if id_token.strip() else {}
    payload = {"source_mode": mode, "query": target_query.strip(), "video_url": target_query.strip(), "max_results": 25}
    try:
        resp = requests.post(f"{service_url.rstrip('/')}/analyze", headers=headers, json=payload, timeout=20)
        if resp.status_code == 404:
            resp = requests.get(
                f"{service_url.rstrip('/')}/",
                headers=headers,
                params={"video_url": target_query.strip(), "mode": mode},
                timeout=20,
            )
        if resp.status_code == 200:
            return resp.json(), "Cloud Run Fast Path 即時解析が完了しました。"
        return None, f"Cloud Run HTTP {resp.status_code}（IAM トークン設定で本番連動、または YouTube API キー直結を使用できます）"
    except Exception as e:
        return None, f"Cloud Run 接続エラー: {e}"