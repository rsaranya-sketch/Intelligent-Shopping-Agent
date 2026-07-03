"""
Streamlit personalised dashboard for the Shopping Agent.

Displays:
  - Product search interface
  - Price trend charts
  - Review analysis (sentiment, fake review %)
  - Product comparison matrix
  - Wishlist & alerts
  - Trending products
  - Sustainability scores
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path when Streamlit runs this file directly
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import asyncio
import json
from datetime import datetime
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from shopping_agent.agent.shopping_agent import ShoppingAgent
from shopping_agent.models import (
    AgentInput,
    AlertType,
    InputModality,
    UserPreferences,
)
from shopping_agent.services.price_service import PriceService
from shopping_agent.services.product_service import ProductService
from shopping_agent.services.review_service import ReviewService

# ── Page config ───────────────────────────────────────────────────────────

st.set_page_config(
    page_title="IBM Granite Shopping Assistant",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🛒 IBM Granite Shopping Assistant")
st.markdown(
    "**AI-powered shopping agent** using IBM Granite, Langflow, and IBM Orchestrate. "
    "Search, compare, analyse reviews, predict prices, and manage your wishlist."
)

# ── State init ────────────────────────────────────────────────────────────

if "user_id" not in st.session_state:
    st.session_state.user_id = "demo_user"
if "preferences" not in st.session_state:
    st.session_state.preferences = UserPreferences(user_id=st.session_state.user_id)
if "product_svc" not in st.session_state:
    st.session_state.product_svc = ProductService()
if "review_svc" not in st.session_state:
    st.session_state.review_svc = ReviewService()
if "price_svc" not in st.session_state:
    st.session_state.price_svc = PriceService()
if "agent" not in st.session_state:
    st.session_state.agent = ShoppingAgent()
if "last_products" not in st.session_state:
    st.session_state.last_products = []

product_svc: ProductService = st.session_state.product_svc
review_svc: ReviewService = st.session_state.review_svc
price_svc: PriceService = st.session_state.price_svc
agent: ShoppingAgent = st.session_state.agent
prefs: UserPreferences = st.session_state.preferences

# ── Sidebar: User preferences ─────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ User Preferences")
    st.session_state.user_id = st.text_input("User ID", value=st.session_state.user_id)

    budget_min, budget_max = st.slider(
        "Budget Range ($)",
        0, 5000, (int(prefs.budget_min), int(prefs.budget_max)),
    )
    prefs.budget_min = float(budget_min)
    prefs.budget_max = float(budget_max)

    brands_input = st.text_input(
        "Preferred Brands (comma-separated)",
        value=", ".join(prefs.preferred_brands),
    )
    prefs.preferred_brands = [b.strip() for b in brands_input.split(",") if b.strip()]

    prefs.sustainability_priority = st.checkbox(
        "Prioritise Sustainability", value=prefs.sustainability_priority
    )

    prefs.urgency = st.selectbox(
        "Urgency", ["urgent", "normal", "flexible"], index=1
    )

    st.markdown("---")
    st.markdown("**Session:** " + st.session_state.user_id)

# ── Main area: Tabs ───────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🔍 Search", "📊 Compare", "💬 Reviews", "💰 Price Trends", "📌 Wishlist & Alerts"]
)

# ────────────────────────────────────────────────────────────────────────────
# TAB 1: Search
# ────────────────────────────────────────────────────────────────────────────

with tab1:
    st.subheader("🔍 Product Search")
    query = st.text_input("What are you looking for?", placeholder="e.g. noise-cancelling headphones")

    col1, col2, col3 = st.columns(3)
    with col1:
        category_filter = st.selectbox(
            "Category",
            ["All", "electronics", "clothing", "home", "sports", "beauty"],
            index=0,
        )
    with col2:
        sort_by = st.selectbox("Sort by", ["relevance", "price_asc", "price_desc", "rating"], index=0)
    with col3:
        limit = st.number_input("Results", min_value=5, max_value=20, value=10, step=1)

    if st.button("🔎 Search", type="primary"):
        with st.spinner("Searching products..."):
            keywords = query.split()
            cat = None if category_filter == "All" else category_filter
            products = asyncio.run(
                product_svc.search(
                    keywords=keywords,
                    category=cat,
                    budget_max=prefs.budget_max,
                    brand_preference=prefs.preferred_brands,
                    sustainability=prefs.sustainability_priority,
                    sort_by=sort_by,
                    limit=limit,
                )
            )
            st.session_state.last_products = products

    if st.session_state.last_products:
        st.success(f"Found {len(st.session_state.last_products)} products")
        for p in st.session_state.last_products:
            with st.expander(f"**{p.title}** — ${p.price} ({p.source})"):
                col_a, col_b = st.columns([1, 3])
                with col_a:
                    st.image(p.image_url, width=120)
                with col_b:
                    st.markdown(f"**Brand:** {p.brand}")
                    st.markdown(f"**Rating:** {p.rating or 'N/A'} ⭐ ({p.review_count} reviews)")
                    if p.original_price:
                        st.markdown(f"~~${p.original_price}~~ **${p.price}** ({p.discount_pct}% off)")
                    else:
                        st.markdown(f"**${p.price}**")
                    st.markdown(f"**Sustainability:** {p.sustainability_score.value}")
                    st.markdown(f"**Features:** {', '.join(p.features[:5])}")
                    st.markdown(f"[View on {p.source}]({p.url})")
                    if st.button(f"➕ Add to Wishlist", key=f"wl_{p.product_id}"):
                        price_svc.add_to_wishlist(st.session_state.user_id, p.product_id)
                        st.success("Added to wishlist!")

# ────────────────────────────────────────────────────────────────────────────
# TAB 2: Compare
# ────────────────────────────────────────────────────────────────────────────

with tab2:
    st.subheader("📊 Product Comparison")
    if st.session_state.last_products:
        st.info("Select 2-5 products from your search results to compare.")
        product_ids_to_compare = st.multiselect(
            "Select products",
            options=[p.product_id for p in st.session_state.last_products],
            format_func=lambda pid: next(
                (p.title for p in st.session_state.last_products if p.product_id == pid), pid
            ),
        )

        if len(product_ids_to_compare) >= 2 and st.button("Compare"):
            selected = [p for p in st.session_state.last_products if p.product_id in product_ids_to_compare]
            df_data = []
            for p in selected:
                df_data.append({
                    "Title": p.title,
                    "Brand": p.brand,
                    "Price": f"${p.price}",
                    "Rating": p.rating or "N/A",
                    "Reviews": p.review_count,
                    "Sustainability": p.sustainability_score.value,
                    "Source": p.source,
                })
            df = pd.DataFrame(df_data)
            st.table(df)

            # Winner logic (simple: highest rating, lowest price)
            sorted_by_rating = sorted(selected, key=lambda x: x.rating or 0, reverse=True)
            winner = sorted_by_rating[0]
            st.success(f"🏆 **Winner:** {winner.title} (best rating: {winner.rating}/5)")
            st.markdown(f"**Reasoning:** Highest overall rating with {winner.review_count} reviews.")

    else:
        st.info("Perform a search first to compare products.")

# ────────────────────────────────────────────────────────────────────────────
# TAB 3: Reviews
# ────────────────────────────────────────────────────────────────────────────

with tab3:
    st.subheader("💬 Review Analysis")
    if st.session_state.last_products:
        product_for_review = st.selectbox(
            "Select product",
            options=st.session_state.last_products,
            format_func=lambda p: p.title,
        )
        if st.button("Analyse Reviews"):
            with st.spinner("Analysing reviews with IBM Granite..."):
                analysis = asyncio.run(review_svc.analyse(product_for_review.product_id, product_for_review.title))
                st.markdown(f"**Total Reviews:** {analysis.total_reviews}")
                st.markdown(f"**Average Rating:** {analysis.avg_rating} / 5.0")
                st.markdown(f"**Sentiment:** {analysis.sentiment_summary}")
                col1, col2 = st.columns(2)
                with col1:
                    st.success("**Pros:**\n" + "\n".join(f"- {pro}" for pro in analysis.pros))
                with col2:
                    st.error("**Cons:**\n" + "\n".join(f"- {con}" for con in analysis.cons))
                st.warning(f"**Fake Review Detection:** {analysis.fake_review_pct:.1f}% suspicious")
                if analysis.fake_review_flags:
                    st.markdown("**Flags:** " + ", ".join(analysis.fake_review_flags))
                st.markdown(f"**Confidence:** {analysis.confidence * 100:.0f}%")
    else:
        st.info("Search for products first.")

# ────────────────────────────────────────────────────────────────────────────
# TAB 4: Price Trends
# ────────────────────────────────────────────────────────────────────────────

with tab4:
    st.subheader("💰 Price Trends & Buy-Time Prediction")
    if st.session_state.last_products:
        product_for_trend = st.selectbox(
            "Select product for trend analysis",
            options=st.session_state.last_products,
            format_func=lambda p: p.title,
            key="trend_select",
        )
        if st.button("Analyse Price Trend"):
            with st.spinner("Analysing 90-day price history..."):
                trend = asyncio.run(price_svc.get_trend(product_for_trend))

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Current Price", f"${trend.current_price}")
                with col2:
                    st.metric("30-day Avg", f"${trend.avg_price_30d}")
                with col3:
                    st.metric("90-day Min", f"${trend.min_price_90d}")

                st.markdown(f"**Trend:** {trend.trend_direction.upper()}")
                st.markdown(f"**Predicted Price (7d):** ${trend.predicted_price_7d}")
                st.markdown(f"**Best Time to Buy:** {trend.best_time_to_buy}")
                if trend.next_sale_prediction:
                    st.info(f"🎉 Next sale prediction: {trend.next_sale_prediction}")

                # Plot price history
                if product_for_trend.price_history:
                    history_df = pd.DataFrame([
                        {"Date": pt.timestamp, "Price": pt.price}
                        for pt in product_for_trend.price_history
                    ])
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=history_df["Date"],
                        y=history_df["Price"],
                        mode="lines+markers",
                        name="Price",
                        line=dict(color="#3b82d4", width=2),
                    ))
                    fig.update_layout(
                        title="90-Day Price History",
                        xaxis_title="Date",
                        yaxis_title="Price (USD)",
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # Create alert
                st.markdown("**Set Price Alert**")
                target_price = st.number_input("Target price ($)", min_value=0.0, value=float(trend.min_price_90d))
                if st.button("Create Alert"):
                    alert = price_svc.create_alert(
                        st.session_state.user_id,
                        product_for_trend.product_id,
                        AlertType.TARGET_PRICE,
                        target_price,
                    )
                    st.success(f"✅ Alert created: {alert.message}")
    else:
        st.info("Search for products first.")

# ────────────────────────────────────────────────────────────────────────────
# TAB 5: Wishlist & Alerts
# ────────────────────────────────────────────────────────────────────────────

with tab5:
    st.subheader("📌 Wishlist")
    wishlist = price_svc.get_wishlist(st.session_state.user_id)
    if wishlist.items:
        wl_data = []
        for item in wishlist.items:
            product = asyncio.run(product_svc.get_by_id(item.product_id))
            wl_data.append({
                "Product ID": item.product_id,
                "Title": product.title if product else "Unknown",
                "Price": f"${product.price}" if product else "N/A",
                "Notes": item.notes,
                "Added": item.added_at.strftime("%Y-%m-%d"),
            })
        st.table(pd.DataFrame(wl_data))
    else:
        st.info("Your wishlist is empty.")

    st.markdown("---")
    st.subheader("🔔 Active Alerts")
    alerts = price_svc.get_user_alerts(st.session_state.user_id)
    if alerts:
        alert_data = []
        for a in alerts:
            product = asyncio.run(product_svc.get_by_id(a.product_id))
            alert_data.append({
                "Alert ID": a.alert_id,
                "Product": product.title if product else a.product_id,
                "Type": a.alert_type.value,
                "Target Price": f"${a.target_price}" if a.target_price else "N/A",
                "Triggered": "✅ Yes" if a.triggered else "⏳ Pending",
                "Message": a.message,
            })
        st.table(pd.DataFrame(alert_data))
    else:
        st.info("No alerts set.")

# ── Trending sidebar widget ───────────────────────────────────────────────

with st.sidebar:
    st.markdown("---")
    st.subheader("🔥 Trending Products")
    trending = asyncio.run(product_svc.get_trending(limit=3))
    for t in trending:
        st.markdown(f"**{t.title}**")
        st.markdown(f"${t.price} | ⭐ {t.rating}")
        st.markdown(f"[View]({t.url})")
        st.markdown("---")

st.markdown("---")
st.caption("Powered by **IBM Granite** 🤖 | Built with ❤️ using LangChain, Streamlit, and IBM Orchestrate")
