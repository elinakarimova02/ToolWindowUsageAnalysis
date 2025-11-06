import pandas as pd

# 1. Load the dataset (adjust path if needed)
df = pd.read_csv("toolwindow_data.csv")

# 2. Sort and initialize
df_sorted = df.sort_values(["user_id", "timestamp"])
episodes = []
state = {}  # user_id -> {"is_open": bool, "open_ts": int, "open_type": str}

for _, row in df_sorted.iterrows():
    uid = row["user_id"]
    ts = int(row["timestamp"])
    event = row["event"]
    ot = row.get("open_type", None)

    if event == "opened":
        user_state = state.get(uid, {"is_open": False})
        if user_state.get("is_open", False):
            # implicit close of previous episode at this timestamp
            open_ts = user_state["open_ts"]
            open_type = user_state["open_type"]
            if ts > open_ts:
                episodes.append({
                    "user_id": uid,
                    "open_ts": open_ts,
                    "close_ts": ts,
                    "duration_ms": ts - open_ts,
                    "open_type": open_type,
                    "close_reason": "implicit_before_new_open"
                })
        # start (or restart) a new episode
        state[uid] = {
            "is_open": True,
            "open_ts": ts,
            "open_type": ot if isinstance(ot, str) and ot.strip() != "" else "unknown"
        }

    elif event == "closed":
        user_state = state.get(uid, {"is_open": False})
        if user_state.get("is_open", False):
            open_ts = user_state["open_ts"]
            open_type = user_state["open_type"]
            if ts > open_ts:
                episodes.append({
                    "user_id": uid,
                    "open_ts": open_ts,
                    "close_ts": ts,
                    "duration_ms": ts - open_ts,
                    "open_type": open_type,
                    "close_reason": "explicit_close"
                })
            state[uid]["is_open"] = False
        else:
            # orphan close: ignore
            pass
# 4. Convert results to DataFrame
episodes_df = pd.DataFrame(episodes)

# 5. Compute duration in seconds/minutes
episodes_df["duration_sec"] = episodes_df["duration_ms"] / 1000.0
episodes_df["duration_min"] = episodes_df["duration_sec"] / 60.0

# 6. Show a preview
print(episodes_df.head())

# 7. Summary statistics and comparison
# ======================================

import matplotlib.pyplot as plt
from scipy import stats

# Filter to valid types only
episodes_df = episodes_df[episodes_df["open_type"].isin(["manual", "auto"])]

# --- Summary statistics ---
summary = (
    episodes_df
    .groupby("open_type")["duration_min"]
    .agg(["count", "mean", "median", "std", "min", "max"])
)
print("\n=== Summary Statistics (minutes) ===")
print(summary)

# --- Mann–Whitney U test (nonparametric) ---
auto = episodes_df.loc[episodes_df["open_type"] == "auto", "duration_sec"]
manual = episodes_df.loc[episodes_df["open_type"] == "manual", "duration_sec"]

u_stat, p_value = stats.mannwhitneyu(auto, manual, alternative="two-sided")
print(f"\n=== Mann–Whitney U Test ===")
print(f"U statistic: {u_stat:.2f}")
print(f"p-value: {p_value:.2e}")

if p_value < 0.05:
    print("Result: Significant difference between manual and auto durations ✅")
else:
    print("Result: No significant difference ❌")

# --- Visualization ---
plt.figure(figsize=(7, 5))
episodes_df.boxplot(column="duration_sec", by="open_type", showfliers=False)
plt.yscale("log")
plt.ylabel("Duration (seconds, log scale)")
plt.title("Tool Window Duration by Open Type")
plt.suptitle("")  # remove default title
plt.tight_layout()
plt.show()