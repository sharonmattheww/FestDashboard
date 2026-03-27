import json
import re
from collections import Counter
from urllib.request import urlopen

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
	page_title="GATEWAYS-2025 Fest Analytics",
	page_icon="📊",
	layout="wide",
)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
	df = pd.read_csv(path)
	df.columns = [c.strip() for c in df.columns]

	text_cols = [
		"Student Name",
		"College",
		"Place",
		"State",
		"Event Name",
		"Event Type",
		"Feedback on Fest",
	]
	for col in text_cols:
		if col in df.columns:
			df[col] = df[col].astype(str).str.strip()

	if "Amount Paid" in df.columns:
		df["Amount Paid"] = pd.to_numeric(df["Amount Paid"], errors="coerce").fillna(0)
	if "Rating" in df.columns:
		df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

	state_map = {
		"Delhi": "NCT of Delhi",
		"Jammu & Kashmir": "Jammu and Kashmir",
		"Andaman and Nicobar": "Andaman & Nicobar Island",
	}
	if "State" in df.columns:
		df["State Map"] = df["State"].replace(state_map)
	else:
		df["State Map"] = ""

	return df


def get_sentiment(feedback: str) -> str:
	positive_words = {
		"excellent",
		"fun",
		"informative",
		"challenging",
		"useful",
		"interesting",
		"engaging",
		"organized",
		"creative",
		"good",
		"practical",
		"well",
		"learning",
		"structured",
	}
	negative_words = {
		"needs",
		"improvement",
		"poor",
		"bad",
		"slow",
		"boring",
		"delay",
		"timing",
	}

	words = set(re.findall(r"[a-zA-Z]+", str(feedback).lower()))
	pos_score = len(words & positive_words)
	neg_score = len(words & negative_words)

	if pos_score > neg_score:
		return "Positive"
	if neg_score > pos_score:
		return "Negative"
	return "Neutral"


def top_feedback_terms(series: pd.Series, top_n: int = 12) -> pd.DataFrame:
	stop_words = {
		"and",
		"the",
		"to",
		"of",
		"in",
		"a",
		"on",
		"for",
		"very",
		"with",
		"is",
		"was",
		"an",
		"event",
		"session",
		"slight",
	}
	all_words = []
	for text in series.dropna().astype(str):
		words = [w.lower() for w in re.findall(r"[a-zA-Z]+", text)]
		all_words.extend([w for w in words if len(w) > 2 and w not in stop_words])

	counts = Counter(all_words).most_common(top_n)
	return pd.DataFrame(counts, columns=["Word", "Frequency"])


def normalize_state_name(value: str) -> str:
	return re.sub(r"[^a-z]", "", str(value).lower())


@st.cache_data
def load_india_geojson() -> dict:
	geojson_urls = [
		"https://raw.githubusercontent.com/geohacker/india/master/state/india_telengana.geojson",
		"https://raw.githubusercontent.com/Anujarya300/bubble_maps/main/data/india_states.geojson",
	]
	for url in geojson_urls:
		try:
			with urlopen(url) as response:
				return json.load(response)
		except Exception:
			continue
	raise RuntimeError("Unable to load India states GeoJSON from known sources.")


def find_state_property_key(india_geojson: dict) -> str:
	features = india_geojson.get("features", [])
	if not features:
		return "ST_NM"
	props = features[0].get("properties", {})
	for key in ["ST_NM", "st_nm", "NAME_1", "STATE", "State_Name", "state"]:
		if key in props:
			return key
	return "ST_NM"


def main() -> None:
	st.title("GATEWAYS-2025 Participation Intelligence Dashboard")
	st.caption("Interactive analysis of participant trends, state distribution, and feedback quality for the core organizing team.")

	data_path = "C5-FestDataset - fest_dataset.csv"
	df = load_data(data_path)

	if df.empty:
		st.error("Dataset is empty. Please check the CSV file.")
		return

	st.sidebar.header("Filter Panel")

	state_options = sorted(df["State"].dropna().unique().tolist()) if "State" in df.columns else []
	college_options = sorted(df["College"].dropna().unique().tolist()) if "College" in df.columns else []
	event_type_options = sorted(df["Event Type"].dropna().unique().tolist()) if "Event Type" in df.columns else []

	selected_states = st.sidebar.multiselect("State", state_options, default=state_options)
	selected_colleges = st.sidebar.multiselect("College", college_options, default=college_options)
	selected_event_types = st.sidebar.multiselect("Event Type", event_type_options, default=event_type_options)

	filtered = df.copy()
	if selected_states:
		filtered = filtered[filtered["State"].isin(selected_states)]
	if selected_colleges:
		filtered = filtered[filtered["College"].isin(selected_colleges)]
	if selected_event_types:
		filtered = filtered[filtered["Event Type"].isin(selected_event_types)]

	if filtered.empty:
		st.warning("No records after applying filters. Please broaden your filter selection.")
		return

	total_participants = int(filtered.shape[0])
	unique_colleges = int(filtered["College"].nunique()) if "College" in filtered.columns else 0
	total_revenue = float(filtered["Amount Paid"].sum()) if "Amount Paid" in filtered.columns else 0.0
	avg_rating = float(filtered["Rating"].mean()) if "Rating" in filtered.columns else 0.0

	c1, c2, c3, c4 = st.columns(4)
	with c1:
		st.metric("Total Participants", total_participants)
	with c2:
		st.metric("Participating Colleges", unique_colleges)
	with c3:
		st.metric("Total Registration (INR)", f"{total_revenue:,.0f}")
	with c4:
		st.metric("Average Rating", f"{avg_rating:.2f}/5")

	st.subheader("Participation Trends")
	left, right = st.columns(2)

	with left:
		event_counts = (
			filtered.groupby("Event Name", as_index=False)
			.size()
			.rename(columns={"size": "Participants"})
			.sort_values("Participants", ascending=False)
		)
		fig_event = px.bar(
			event_counts,
			x="Event Name",
			y="Participants",
			color="Participants",
			color_continuous_scale="oranges",
			title="Participants by Event",
		)
		fig_event.update_layout(coloraxis_showscale=False, xaxis_title="Event", yaxis_title="Count")
		st.plotly_chart(fig_event, use_container_width=True)

	with right:
		college_counts = (
			filtered.groupby("College", as_index=False)
			.size()
			.rename(columns={"size": "Participants"})
			.sort_values("Participants", ascending=False)
			.head(12)
		)
		fig_college = px.bar(
			college_counts,
			x="Participants",
			y="College",
			orientation="h",
			color="Participants",
			color_continuous_scale="sunset",
			title="Top Colleges by Participation",
		)
		fig_college.update_layout(coloraxis_showscale=False, xaxis_title="Participants", yaxis_title="College")
		st.plotly_chart(fig_college, use_container_width=True)

	st.subheader("Statewise Participation Map")

	state_counts = (
		filtered.groupby(["State", "State Map"], as_index=False)
		.size()
		.rename(columns={"size": "Participants"})
	)
	try:
		india_geojson = load_india_geojson()
		state_key = find_state_property_key(india_geojson)
		state_lookup = pd.DataFrame(
			[
				feature.get("properties", {}).get(state_key, "")
				for feature in india_geojson.get("features", [])
			],
			columns=["Geo State"],
		)
		state_lookup = state_lookup[state_lookup["Geo State"].astype(str).str.len() > 0].drop_duplicates()
		state_lookup["State Norm"] = state_lookup["Geo State"].apply(normalize_state_name)

		state_counts["State Norm"] = state_counts["State Map"].apply(normalize_state_name)
		map_df = state_lookup.merge(state_counts, on="State Norm", how="left")
		map_df["Participants"] = map_df["Participants"].fillna(0).astype(int)
		map_df["State"] = map_df["State"].fillna(map_df["Geo State"])

		fig_map = px.choropleth(
			map_df,
			geojson=india_geojson,
			featureidkey=f"properties.{state_key}",
			locations="Geo State",
			color="Participants",
			color_continuous_scale="YlOrRd",
			hover_name="State",
			hover_data={"Participants": True, "Geo State": False},
			title="Statewise Participant Distribution in India",
		)
		fig_map.update_geos(fitbounds="locations", visible=False)
		fig_map.update_layout(margin={"r": 0, "t": 50, "l": 0, "b": 0})
		st.plotly_chart(fig_map, use_container_width=True)
	except RuntimeError as exc:
		st.warning(f"India map data could not be loaded: {exc}")

	st.subheader("Feedback and Rating Analysis")
	f1, f2, f3 = st.columns(3)

	with f1:
		rating_counts = (
			filtered.groupby("Rating", as_index=False)
			.size()
			.rename(columns={"size": "Count"})
			.sort_values("Rating")
		)
		fig_rating = px.bar(
			rating_counts,
			x="Rating",
			y="Count",
			title="Rating Distribution",
			color="Count",
			color_continuous_scale="Teal",
		)
		fig_rating.update_layout(coloraxis_showscale=False)
		st.plotly_chart(fig_rating, use_container_width=True)

	with f2:
		sentiment_df = filtered[["Feedback on Fest"]].copy()
		sentiment_df["Sentiment"] = sentiment_df["Feedback on Fest"].apply(get_sentiment)
		sentiment_counts = (
			sentiment_df.groupby("Sentiment", as_index=False)
			.size()
			.rename(columns={"size": "Count"})
			.sort_values("Count", ascending=False)
		)
		fig_sentiment = px.pie(
			sentiment_counts,
			names="Sentiment",
			values="Count",
			title="Feedback Sentiment Split",
			color="Sentiment",
			color_discrete_map={"Positive": "#16a34a", "Neutral": "#f59e0b", "Negative": "#ef4444"},
		)
		st.plotly_chart(fig_sentiment, use_container_width=True)

	with f3:
		words_df = top_feedback_terms(filtered["Feedback on Fest"], top_n=10)
		if words_df.empty:
			st.info("Not enough feedback text for word analysis.")
		else:
			fig_words = px.bar(
				words_df,
				x="Frequency",
				y="Word",
				orientation="h",
				color="Frequency",
				color_continuous_scale="Mint",
				title="Most Frequent Feedback Terms",
			)
			fig_words.update_layout(coloraxis_showscale=False)
			st.plotly_chart(fig_words, use_container_width=True)

	st.subheader("Filtered Records")
	st.dataframe(
		filtered[
			[
				"Student Name",
				"College",
				"State",
				"Event Name",
				"Event Type",
				"Amount Paid",
				"Rating",
				"Feedback on Fest",
			]
		],
		use_container_width=True,
		hide_index=True,
	)


if __name__ == "__main__":
	main()
