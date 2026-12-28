from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Data & AI Salary Insights Dashboard",
    layout="wide"
)

# โหลดฟอนต์ภาษาไทย Sarabun โดยไม่ทับไอคอนระบบของ Streamlit
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sarabun:wght@400;500;700&display=swap');
    html, body, .stApp, h1, h2, h3, p, label, input, select, textarea {
        font-family: 'Sarabun', 'Tahoma', sans-serif;
    }
    .filter-count-pill {
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 8px 12px;
        text-align: center;
        font-size: 13.5px;
        font-weight: 700;
        color: #334155;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ชุดสี: โทนเทาเรียบสำหรับโครงสร้างและข้อมูลรอง + สีน้ำเงินสด (#1D4ED8) สำหรับเส้นกราฟและจุดเน้นสำคัญ
THEME = {
    "primary":        "#1D4ED8",  # สีเน้นหลัก: เส้นกราฟ / จุดไฮไลต์ / กลุ่มสูงสุด / US
    "secondary":      "#94A3B8",  # ข้อมูลรองระดับกลาง
    "muted":          "#CBD5E1",  # ข้อมูลรองระดับอ่อน / เส้นบริบท
    "muted_light":    "#E2E8F0",  # แท่งต่ำสุด / เส้นตาราง
    "mean":           "#475569",  # เส้นประค่าเฉลี่ย (Mean)
    "median":         "#1D4ED8",  # เส้นทึบค่ามัธยฐาน (Median)
    "text_primary":   "#1E293B",
    "text_secondary": "#475569",
    "grid":           "#E2E8F0",
    "bg":             "#FFFFFF"
}

FONT_FAMILY = "Sarabun, Tahoma, sans-serif"
EXPERIENCE_ORDER = ["Entry-level", "Mid-level", "Senior-level", "Executive"]
SIZE_ORDER = ["Small", "Medium", "Large"]
SIZE_COLOR_MAP = {"Small": "#CBD5E1", "Medium": "#94A3B8", "Large": "#1D4ED8"}
MODE_COLOR_MAP = {"On-site": "#1D4ED8", "Remote": "#64748B", "Hybrid": "#CBD5E1"}
COUNTRY_COLOR_MAP = {"United States": THEME["primary"], "Other Countries": THEME["secondary"]}

BASE_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "data_ai_salary_prepared.csv")


@st.cache_resource
def load_model_and_meta():
    model = joblib.load(BASE_DIR / "best_salary_model.pkl")
    meta = joblib.load(BASE_DIR / "salary_tier_meta.pkl")
    return model, meta


def apply_plotly_theme(fig, title, xaxis_title, yaxis_title, top_margin=85, right_margin=28):
    fig.update_layout(
        title=dict(
            text=title,
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(size=15, color=THEME["text_primary"], family=FONT_FAMILY)
        ),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template="plotly_white",
        paper_bgcolor=THEME["bg"],
        plot_bgcolor=THEME["bg"],
        font=dict(family=FONT_FAMILY, size=12, color=THEME["text_primary"]),
        xaxis=dict(
            gridcolor=THEME["grid"],
            title_font=dict(size=12, color=THEME["text_secondary"]),
            tickfont=dict(color=THEME["text_secondary"], size=11)
        ),
        yaxis=dict(
            gridcolor=THEME["grid"],
            title_font=dict(size=12, color=THEME["text_secondary"]),
            tickfont=dict(color=THEME["text_secondary"], size=11)
        ),
        legend=dict(font=dict(size=12, color=THEME["text_secondary"])),
        margin=dict(t=top_margin, b=50, l=55, r=right_margin)
    )
    return fig


df = load_data()
model, meta = load_model_and_meta()

years_all = sorted(df["work_year"].unique().tolist())
year_min_all, year_max_all = int(min(years_all)), int(max(years_all))
ALL_YEARS_LABEL = f"ทั้งหมด ({year_min_all}–{year_max_all})"

year_options = [ALL_YEARS_LABEL] + [str(int(y)) for y in sorted(years_all, reverse=True)]
exp_options = ["ทั้งหมด"] + EXPERIENCE_ORDER
job_cats_all = sorted(df["job_category"].unique().tolist())
job_options = ["ทั้งหมด"] + job_cats_all
work_modes_all = [m for m in ["On-site", "Hybrid", "Remote"] if m in df["work_mode"].dropna().unique()]
mode_options = ["ทั้งหมด"] + work_modes_all
loc_options = ["ทั้งหมด", "United States", "Other Countries"]

# ค่าเริ่มต้นของตัวกรองทั้ง 5 ช่องใน session_state
DEFAULTS = {
    "flt_year": ALL_YEARS_LABEL,
    "flt_exp": "ทั้งหมด",
    "flt_job": "ทั้งหมด",
    "flt_mode": "ทั้งหมด",
    "flt_loc": "ทั้งหมด"
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_filters():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


# --- แถบตัวกรองด้านข้าง (Sidebar Filters: Dropdown เหมือนกันทั้ง 5 ช่อง) ---
st.sidebar.subheader("ตัวกรองข้อมูล")
count_placeholder = st.sidebar.empty()

selected_year = st.sidebar.selectbox("ปีที่ทำงาน", year_options, key="flt_year")
selected_exp = st.sidebar.selectbox("ระดับประสบการณ์", exp_options, key="flt_exp")
selected_job = st.sidebar.selectbox("กลุ่มงานหลัก", job_options, key="flt_job")
selected_mode = st.sidebar.selectbox("รูปแบบการทำงาน", mode_options, key="flt_mode")
selected_loc = st.sidebar.selectbox("ที่ตั้งบริษัท", loc_options, key="flt_loc")

st.sidebar.button("รีเซ็ตตัวกรองทั้งหมด", on_click=reset_filters, use_container_width=True)

# กรองข้อมูลฐาน (ยังไม่กรองปี) เพื่อใช้สร้างเส้นบริบทในกราฟแนวโน้มกรณีเลือกปีเดียว
df_base_no_year = df.copy()
if selected_exp != "ทั้งหมด":
    df_base_no_year = df_base_no_year[df_base_no_year["experience_label"] == selected_exp]
if selected_job != "ทั้งหมด":
    df_base_no_year = df_base_no_year[df_base_no_year["job_category"] == selected_job]
if selected_mode != "ทั้งหมด":
    df_base_no_year = df_base_no_year[df_base_no_year["work_mode"] == selected_mode]
if selected_loc != "ทั้งหมด":
    df_base_no_year = df_base_no_year[df_base_no_year["location_group"] == selected_loc]

if selected_year == ALL_YEARS_LABEL:
    df_filtered = df_base_no_year.copy()
else:
    df_filtered = df_base_no_year[df_base_no_year["work_year"] == int(selected_year)].copy()

count_placeholder.markdown(
    f'<div class="filter-count-pill">กำลังแสดง {len(df_filtered):,} / {len(df):,} รายการ</div>',
    unsafe_allow_html=True
)

# --- ส่วนหัวแดชบอร์ด ---
st.title("Data & AI Salary Insights Dashboard")
st.caption(
    f"วิเคราะห์โครงสร้างและแนวโน้มค่าตอบแทนสายงาน Data & AI (ข้อมูลปี {year_min_all}–{year_max_all} | "
    f"เฉพาะพนักงาน Full-time จำนวน {len(df):,} รายการ) พร้อมระบบจำแนกระดับรายได้ด้วย Machine Learning"
)

# --- แถบตัวชี้วัดหลัก (KPI Cards ในกรอบขอบบาง) ---
if df_filtered.empty:
    st.warning("ไม่พบรายการข้อมูลตามเงื่อนไขตัวกรองที่เลือก กรุณาปรับตัวกรองด้านซ้ายหรือกดรีเซ็ตตัวกรอง (แท็บทำนายระดับรายได้ยังคงใช้งานได้ตามปกติ)")
    st.button("รีเซ็ตตัวกรองทั้งหมด", on_click=reset_filters, key="reset_top")
else:
    filtered_mean = float(df_filtered["salary_in_usd"].mean())
    filtered_median = float(df_filtered["salary_in_usd"].median())
    filtered_monthly_mean = float(df_filtered["monthly_salary_usd"].mean())
    filtered_monthly_median = float(df_filtered["monthly_salary_usd"].median())
    pct_of_total = len(df_filtered) / len(df) * 100

    remote_pct = (df_filtered["work_mode"] == "Remote").mean() * 100
    onsite_pct = (df_filtered["work_mode"] == "On-site").mean() * 100
    hybrid_pct = (df_filtered["work_mode"] == "Hybrid").mean() * 100

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        with st.container(border=True):
            st.metric("จำนวนข้อมูลที่กรอง", f"{len(df_filtered):,} รายการ")
            st.caption(f"คิดเป็น {pct_of_total:.1f}% ของข้อมูลทั้งหมด")
    with col2:
        with st.container(border=True):
            st.metric("ค่ามัธยฐานรายได้", f"${filtered_median:,.0f}")
            st.caption(f"USD / ปี (ประมาณ ${filtered_monthly_median:,.0f} / เดือน)")
    with col3:
        with st.container(border=True):
            st.metric("ค่าเฉลี่ยรายได้", f"${filtered_mean:,.0f}")
            st.caption(f"USD / ปี (ประมาณ ${filtered_monthly_mean:,.0f} / เดือน)")
    with col4:
        with st.container(border=True):
            st.metric("สัดส่วนทำงาน Remote", f"{remote_pct:.1f}%")
            st.caption(f"On-site {onsite_pct:.1f}% | Hybrid {hybrid_pct:.1f}%")

# --- แบ่งหน้าจอเป็น 3 แท็บหลัก (ไม่มีอีโมจิ) ---
tab1, tab2, tab3 = st.tabs([
    "ภาพรวมและแนวโน้มตลาด",
    "เจาะลึกปัจจัยค่าตอบแทน",
    "ทำนายระดับรายได้ (AI)"
])

with tab1:
    if df_filtered.empty:
        st.info("ไม่พบข้อมูลสำหรับแสดงกราฟในแท็บนี้ กรุณากดปุ่ม 'รีเซ็ตตัวกรองทั้งหมด'")
        st.button("รีเซ็ตตัวกรองทั้งหมด", on_click=reset_filters, key="reset_tab1")
    else:
        c1, c2 = st.columns(2)

        with c1:
            with st.container(border=True):
                yearly_ctx = (
                    df_base_no_year.groupby("work_year")["salary_in_usd"]
                    .agg(count="count", mean="mean", median="median")
                    .reset_index()
                    .sort_values("work_year")
                )

                fig_trend = go.Figure()

                if selected_year == ALL_YEARS_LABEL:
                    # โหมดทุกปี: เส้นมัธยฐานสีน้ำเงินสด (#1D4ED8) นำสายตา + เส้นเฉลี่ยสีเทาประเป็นเส้นอ้างอิง
                    mean_texts = [""] * (len(yearly_ctx) - 1) + [f"${yearly_ctx['mean'].iloc[-1]:,.0f}"]
                    med_texts = [""] * (len(yearly_ctx) - 1) + [f"${yearly_ctx['median'].iloc[-1]:,.0f}"]
                    last_mean = float(yearly_ctx["mean"].iloc[-1])
                    last_med = float(yearly_ctx["median"].iloc[-1])
                    mean_pos = "top center" if last_mean >= last_med else "bottom center"
                    med_pos = "bottom center" if last_mean >= last_med else "top center"

                    fig_trend.add_trace(go.Scatter(
                        x=yearly_ctx["work_year"], y=yearly_ctx["mean"],
                        mode="lines+markers+text",
                        name="ค่าเฉลี่ย (Mean)",
                        line=dict(color=THEME["secondary"], width=2.2, dash="dash"),
                        marker=dict(symbol="circle", size=7, color=THEME["secondary"]),
                        text=mean_texts,
                        textposition=mean_pos,
                        textfont=dict(size=11, color=THEME["text_secondary"]),
                        customdata=yearly_ctx["count"],
                        hovertemplate="ปี %{x}<br>ค่าเฉลี่ย: $%{y:,.0f}/ปี<br>จำนวนรายการ: %{customdata:,}<extra></extra>"
                    ))
                    fig_trend.add_trace(go.Scatter(
                        x=yearly_ctx["work_year"], y=yearly_ctx["median"],
                        mode="lines+markers+text",
                        name="ค่ามัธยฐาน (Median)",
                        line=dict(color=THEME["primary"], width=3.2, dash="solid"),
                        marker=dict(symbol="circle", size=8, color=THEME["primary"]),
                        text=med_texts,
                        textposition=med_pos,
                        textfont=dict(size=12, color=THEME["primary"]),
                        customdata=yearly_ctx["count"],
                        hovertemplate="ปี %{x}<br>ค่ามัธยฐาน: $%{y:,.0f}/ปี<br>จำนวนรายการ: %{customdata:,}<extra></extra>"
                    ))
                    trend_title = "แนวโน้มรายได้เฉลี่ยและค่ามัธยฐานรายปี (USD/ปี)"
                    trend_caption = "เส้นทึบสีน้ำเงินคือค่ามัธยฐาน (Median) และเส้นประสีเทาคือค่าเฉลี่ย (Mean) ชี้เมาส์เพื่อดูรายละเอียดแต่ละปี"
                else:
                    # โหมดเลือกปีเดียว: คงเส้นบริบท 2020–2025 เป็นสีเทาอ่อน แล้วไฮไลต์ปีที่เลือกด้วยสีน้ำเงินสด (#1D4ED8)
                    sel_yr_int = int(selected_year)
                    fig_trend.add_trace(go.Scatter(
                        x=yearly_ctx["work_year"], y=yearly_ctx["median"],
                        mode="lines+markers",
                        name="บริบทปีอื่น (Median)",
                        line=dict(color=THEME["muted"], width=2.5),
                        marker=dict(size=7, color=THEME["muted"]),
                        customdata=yearly_ctx["count"],
                        hovertemplate="ปี %{x}<br>ค่ามัธยฐาน: $%{y:,.0f}/ปี<br>จำนวนรายการ: %{customdata:,}<extra></extra>"
                    ))
                    sel_row = yearly_ctx[yearly_ctx["work_year"] == sel_yr_int]
                    if not sel_row.empty:
                        sel_val = float(sel_row["median"].iloc[0])
                        sel_cnt = int(sel_row["count"].iloc[0])
                        fig_trend.add_trace(go.Scatter(
                            x=[sel_yr_int], y=[sel_val],
                            mode="markers+text",
                            name=f"ปีที่เลือก ({sel_yr_int})",
                            marker=dict(size=13, color=THEME["primary"], line=dict(color="#FFFFFF", width=2)),
                            text=[f"ปี {sel_yr_int}: ${sel_val:,.0f}"],
                            textposition="top center",
                            textfont=dict(size=12, color=THEME["primary"]),
                            hovertemplate=f"ปี {sel_yr_int} (ที่เลือก)<br>ค่ามัธยฐาน: ${sel_val:,.0f}/ปี<br>จำนวนรายการ: {sel_cnt:,}<extra></extra>"
                        ))
                    trend_title = f"แนวโน้มค่ามัธยฐานรายปี — เน้นปี {sel_yr_int} เทียบกับปีอื่น"
                    trend_caption = f"คงเส้นแนวโน้มปี {year_min_all}–{year_max_all} ไว้เป็นสีเทาอ่อนเพื่อเปรียบเทียบบริบท และเน้นปี {sel_yr_int} ด้วยสีน้ำเงิน"

                apply_plotly_theme(
                    fig_trend,
                    trend_title,
                    "ปีที่ทำงาน (Work Year)",
                    "รายได้ต่อปี (USD)",
                    top_margin=95
                )
                yr_vals = yearly_ctx["work_year"].tolist()
                fig_trend.update_xaxes(
                    tickmode="array",
                    tickvals=yr_vals,
                    ticktext=[str(int(y)) for y in yr_vals]
                )
                fig_trend.update_yaxes(tickformat=",.0f")
                fig_trend.update_layout(
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
                )
                st.plotly_chart(fig_trend, use_container_width=True)
                st.caption(trend_caption)

        with c2:
            with st.container(border=True):
                fig_dist = px.histogram(
                    df_filtered,
                    x="salary_in_usd",
                    nbins=40,
                    color_discrete_sequence=[THEME["secondary"]]
                )
                fig_dist.update_traces(opacity=0.82)

                mean_on_right = filtered_mean >= filtered_median
                fig_dist.add_vline(
                    x=filtered_median, line_dash="solid", line_color=THEME["primary"], line_width=2.6
                )
                fig_dist.add_vline(
                    x=filtered_mean, line_dash="dash", line_color=THEME["text_primary"], line_width=2.0
                )
                fig_dist.add_annotation(
                    x=filtered_mean, y=1.02, yref="paper",
                    text=f"Mean: ${filtered_mean:,.0f}",
                    showarrow=False,
                    xanchor="left" if mean_on_right else "right",
                    xshift=6 if mean_on_right else -6,
                    yshift=10,
                    font=dict(size=11.5, color=THEME["text_secondary"], family=FONT_FAMILY)
                )
                fig_dist.add_annotation(
                    x=filtered_median, y=0.95, yref="paper",
                    text=f"Median: ${filtered_median:,.0f}",
                    showarrow=False,
                    xanchor="right" if mean_on_right else "left",
                    xshift=-6 if mean_on_right else 6,
                    yshift=-2,
                    font=dict(size=12, color=THEME["primary"], family=FONT_FAMILY)
                )

                apply_plotly_theme(
                    fig_dist,
                    "การกระจายรายได้ต่อปี (USD/ปี)",
                    "รายได้ต่อปี (USD)",
                    "จำนวนรายการ",
                    top_margin=95
                )
                fig_dist.update_xaxes(tickformat=",.0f")
                fig_dist.update_yaxes(tickformat=",.0f")
                st.plotly_chart(fig_dist, use_container_width=True)
                st.caption("แท่งสีเทาแสดงความถี่ของรายได้ พร้อมเส้นทึบสีน้ำเงินแสดงค่ามัธยฐาน และเส้นประแสดงค่าเฉลี่ย")

with tab2:
    if df_filtered.empty:
        st.info("ไม่พบข้อมูลสำหรับแสดงกราฟในแท็บนี้ กรุณากดปุ่ม 'รีเซ็ตตัวกรองทั้งหมด'")
        st.button("รีเซ็ตตัวกรองทั้งหมด", on_click=reset_filters, key="reset_tab2")
    else:
        c3, c4 = st.columns(2)

        with c3:
            with st.container(border=True):
                job_avg = (
                    df_filtered.groupby("job_category")["salary_in_usd"]
                    .agg(count="count", mean="mean")
                    .sort_values(by="mean", ascending=False)
                    .reset_index()
                )
                job_avg["color_group"] = np.where(
                    job_avg["mean"] >= filtered_mean,
                    "เท่ากับหรือสูงกว่าค่าเฉลี่ย",
                    "ต่ำกว่าค่าเฉลี่ย"
                )
                fig_job = px.bar(
                    job_avg,
                    x="mean",
                    y="job_category",
                    color="color_group",
                    orientation="h",
                    text=[f"${v:,.0f} (n={n:,})" for v, n in zip(job_avg["mean"], job_avg["count"])],
                    custom_data=["count"],
                    color_discrete_map={
                        "เท่ากับหรือสูงกว่าค่าเฉลี่ย": THEME["primary"],
                        "ต่ำกว่าค่าเฉลี่ย": THEME["muted"]
                    }
                )
                fig_job.update_traces(
                    textposition="outside",
                    textfont=dict(size=11, color=THEME["text_primary"]),
                    hovertemplate="<b>%{y}</b><br>รายได้เฉลี่ย: $%{x:,.0f}/ปี<br>จำนวนรายการ: %{customdata[0]:,}<extra></extra>"
                )
                fig_job.add_vline(
                    x=filtered_mean, line_dash="dash", line_color=THEME["mean"], line_width=2.0,
                    annotation_text=f"ค่าเฉลี่ยที่กรอง: ${filtered_mean:,.0f}",
                    annotation_position="bottom right",
                    annotation_font=dict(size=11.5, color=THEME["text_secondary"], family=FONT_FAMILY)
                )
                apply_plotly_theme(
                    fig_job,
                    "รายได้เฉลี่ยต่อปีแยกตามกลุ่มงานหลัก (USD/ปี)",
                    "รายได้เฉลี่ยต่อปี (USD)",
                    "กลุ่มงานหลัก",
                    top_margin=95
                )
                fig_job.update_yaxes(autorange="reversed")
                fig_job.update_xaxes(range=[0, job_avg["mean"].max() * 1.34], tickformat=",.0f")
                fig_job.update_layout(
                    legend=dict(title_text="", orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0)
                )
                st.plotly_chart(fig_job, use_container_width=True)

        with c4:
            with st.container(border=True):
                fig_exp = px.box(
                    df_filtered,
                    x="experience_label",
                    y="salary_in_usd",
                    color="location_group",
                    category_orders={
                        "experience_label": EXPERIENCE_ORDER,
                        "location_group": ["United States", "Other Countries"]
                    },
                    color_discrete_map=COUNTRY_COLOR_MAP
                )
                fig_exp.update_traces(marker=dict(opacity=0.28, size=4))
                apply_plotly_theme(
                    fig_exp,
                    "การกระจายรายได้ตามระดับประสบการณ์และที่ตั้งบริษัท",
                    "ระดับประสบการณ์",
                    "รายได้ต่อปี (USD)",
                    top_margin=95
                )
                fig_exp.update_yaxes(tickformat=",.0f")
                fig_exp.update_layout(
                    legend=dict(title_text="ที่ตั้งบริษัท", orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0)
                )
                st.plotly_chart(fig_exp, use_container_width=True)

        c5, c6 = st.columns(2)

        with c5:
            with st.container(border=True):
                mode_present = [m for m in ["On-site", "Hybrid", "Remote"] if m in df_filtered["work_mode"].unique()]
                mode_avg = (
                    df_filtered.groupby("work_mode")["salary_in_usd"]
                    .agg(count="count", mean="mean")
                    .reindex(mode_present)
                    .reset_index()
                )
                mode_ticktext = [f"{m}<br>(n={n:,})" for m, n in zip(mode_avg["work_mode"], mode_avg["count"])]

                fig_mode = px.bar(
                    mode_avg,
                    x="work_mode",
                    y="mean",
                    color="work_mode",
                    category_orders={"work_mode": mode_present},
                    text=[f"${v:,.0f}" for v in mode_avg["mean"]],
                    custom_data=["count"],
                    color_discrete_map=MODE_COLOR_MAP
                )
                fig_mode.update_traces(
                    textposition="outside",
                    textfont=dict(size=12, color=THEME["text_primary"]),
                    hovertemplate="<b>%{x}</b><br>รายได้เฉลี่ย: $%{y:,.0f}/ปี<br>จำนวนรายการ: %{customdata[0]:,}<extra></extra>"
                )
                apply_plotly_theme(
                    fig_mode,
                    "รายได้เฉลี่ยต่อปีตามรูปแบบการทำงาน",
                    "รูปแบบการทำงาน (พร้อมจำนวนรายการ)",
                    "รายได้เฉลี่ยต่อปี (USD)",
                    top_margin=80
                )
                fig_mode.update_xaxes(tickmode="array", tickvals=mode_present, ticktext=mode_ticktext)
                fig_mode.update_yaxes(range=[0, mode_avg["mean"].max() * 1.2], tickformat=",.0f")
                fig_mode.update_layout(showlegend=False)
                st.plotly_chart(fig_mode, use_container_width=True)
                st.caption(
                    "หมายเหตุ: สัดส่วนกลุ่มงาน ประเทศ และปีที่ทำงานในแต่ละรูปแบบงานแตกต่างกันมาก "
                    "(โดยเฉพาะกลุ่ม Hybrid ที่มีจำนวนตัวอย่างน้อยกว่ากลุ่มอื่นมาก) จึงยังไม่สามารถสรุปเชิงสาเหตุได้โดยตรง"
                )

        with c6:
            with st.container(border=True):
                size_present = [s for s in SIZE_ORDER if s in df_filtered["company_size_label"].unique()]
                size_avg = (
                    df_filtered.groupby("company_size_label")["salary_in_usd"]
                    .agg(count="count", mean="mean")
                    .reindex(size_present)
                    .reset_index()
                )
                size_ticktext = [f"{s}<br>(n={n:,})" for s, n in zip(size_avg["company_size_label"], size_avg["count"])]

                fig_size = px.bar(
                    size_avg,
                    x="company_size_label",
                    y="mean",
                    color="company_size_label",
                    category_orders={"company_size_label": size_present},
                    text=[f"${v:,.0f}" for v in size_avg["mean"]],
                    custom_data=["count"],
                    color_discrete_map=SIZE_COLOR_MAP
                )
                fig_size.update_traces(
                    textposition="outside",
                    textfont=dict(size=12, color=THEME["text_primary"]),
                    hovertemplate="<b>%{x}</b><br>รายได้เฉลี่ย: $%{y:,.0f}/ปี<br>จำนวนรายการ: %{customdata[0]:,}<extra></extra>"
                )
                apply_plotly_theme(
                    fig_size,
                    "รายได้เฉลี่ยต่อปีตามขนาดบริษัท (Small → Medium → Large)",
                    "ขนาดบริษัท (พร้อมจำนวนรายการ)",
                    "รายได้เฉลี่ยต่อปี (USD)",
                    top_margin=80
                )
                fig_size.update_xaxes(tickmode="array", tickvals=size_present, ticktext=size_ticktext)
                fig_size.update_yaxes(range=[0, size_avg["mean"].max() * 1.2], tickformat=",.0f")
                fig_size.update_layout(showlegend=False)
                st.plotly_chart(fig_size, use_container_width=True)

with tab3:
    col_form, col_result = st.columns([1.0, 1.35])

    with col_form:
        with st.container(border=True):
            st.subheader("กำหนดคุณสมบัติและลักษณะงาน")
            st.caption("เลือกเงื่อนไขทั้ง 6 ปัจจัยแล้วกดปุ่มด้านล่าง (ทำงานแยกจากตัวกรองด้านข้าง)")

            f1, f2 = st.columns(2)
            with f1:
                in_year = st.selectbox("ปีที่ทำงาน", sorted(df["work_year"].unique(), reverse=True), key="pred_year")
                in_job = st.selectbox("กลุ่มงานหลัก", job_cats_all, key="pred_job")
                locations = sorted(df["company_location"].unique().tolist())
                default_loc_idx = locations.index("US") if "US" in locations else 0
                in_loc = st.selectbox("รหัสประเทศที่ตั้งบริษัท", locations, index=default_loc_idx, key="pred_loc")
            with f2:
                in_exp = st.selectbox("ระดับประสบการณ์", EXPERIENCE_ORDER, index=1, key="pred_exp")
                in_mode = st.selectbox("รูปแบบการทำงาน", work_modes_all, key="pred_mode")
                in_size = st.selectbox("ขนาดบริษัท", SIZE_ORDER, index=1, key="pred_size")

            current_inputs = {
                "work_year": int(in_year),
                "experience_label": in_exp,
                "job_category": in_job,
                "work_mode": in_mode,
                "company_location": in_loc,
                "company_size_label": in_size
            }

            if st.button("ประเมินระดับรายได้", type="primary", use_container_width=True):
                input_df = pd.DataFrame([current_inputs])
                st.session_state["last_pred"] = {
                    "inputs": current_inputs.copy(),
                    "pred_class": int(model.predict(input_df)[0]),
                    "proba": model.predict_proba(input_df)[0].tolist()
                }

    with col_result:
        with st.container(border=True):
            st.subheader("ผลการจำแนกระดับรายได้")

            if "last_pred" not in st.session_state:
                st.info("เลือกเงื่อนไขด้านซ้ายแล้วกดปุ่ม 'ประเมินระดับรายได้' เพื่อดูผลทำนายและความน่าจะเป็นของแต่ละกลุ่ม")
            else:
                last_pred = st.session_state["last_pred"]
                used_inputs = last_pred["inputs"]
                pred_class = last_pred["pred_class"]
                proba = np.array(last_pred["proba"])

                if used_inputs != current_inputs:
                    st.warning("คุณได้แก้ไขเงื่อนไขบางรายการ กรุณากดปุ่ม 'ประเมินระดับรายได้' อีกครั้งเพื่ออัปเดตผลลัพธ์")

                st.caption(
                    f"เงื่อนไขที่ใช้คำนวณ: ปี {used_inputs['work_year']} | "
                    f"{used_inputs['experience_label']} | {used_inputs['job_category']} | "
                    f"{used_inputs['work_mode']} | ประเทศ {used_inputs['company_location']} | "
                    f"ขนาด {used_inputs['company_size_label']}"
                )

                labels = meta["labels"]
                bins = meta["bins"]
                pred_label = labels[pred_class]
                low_bound = bins[pred_class]
                high_bound = bins[pred_class + 1]

                if pred_class == 0:
                    range_text = f"ตั้งแต่ ${low_bound:,.0f} ถึง ${high_bound:,.0f} / ปี"
                else:
                    range_text = f"มากกว่า ${low_bound:,.0f} ถึง ${high_bound:,.0f} / ปี"

                st.success(f"ผลการทำนายระดับรายได้: **{pred_label}** ({range_text} หรือประมาณ ${low_bound/12:,.0f}–${high_bound/12:,.0f} / เดือน)")

                prob_df = pd.DataFrame({
                    "ระดับรายได้": labels,
                    "ความน่าจะเป็น (%)": np.round(proba * 100, 2)
                })
                prob_colors = [THEME["primary"] if i == pred_class else THEME["muted"] for i in range(len(labels))]
                fig_prob = go.Figure(go.Bar(
                    x=prob_df["ความน่าจะเป็น (%)"],
                    y=prob_df["ระดับรายได้"],
                    orientation="h",
                    marker_color=prob_colors,
                    text=[f"{v:.2f}%" for v in prob_df["ความน่าจะเป็น (%)"]],
                    textposition="outside",
                    textfont=dict(size=12, color=THEME["text_primary"]),
                    cliponaxis=False
                ))
                apply_plotly_theme(
                    fig_prob,
                    "ความน่าจะเป็นของแต่ละระดับรายได้ (%)",
                    "ความน่าจะเป็น (%)",
                    "ระดับรายได้",
                    top_margin=65,
                    right_margin=60
                )
                fig_prob.update_xaxes(range=[0, 100])
                fig_prob.update_yaxes(autorange="reversed")
                fig_prob.update_layout(height=270)
                st.plotly_chart(fig_prob, use_container_width=True)

                with st.expander("ประสิทธิภาพและข้อสังเกตของแบบจำลอง", expanded=False):
                    m_info = meta.get("metrics", {})
                    cv_info = meta.get("cv_metrics", {})
                    model_name = meta.get("best_model_name", "XGBoost")

                    perf_lines = [f"- **โมเดลที่เลือกใช้:** {model_name}"]
                    if cv_info:
                        perf_lines.append(
                            f"- **5-Fold CV (Training):** Accuracy {cv_info.get('accuracy', 0)*100:.2f}% "
                            f"(±{cv_info.get('accuracy_std', 0)*100:.2f}%), "
                            f"F1 {cv_info.get('f1_weighted', 0)*100:.2f}%"
                        )
                    if m_info:
                        perf_lines.append(
                            f"- **Held-out Test Set:** Accuracy {m_info.get('accuracy', 0)*100:.2f}%, "
                            f"F1 (Weighted) {m_info.get('f1_weighted', 0)*100:.2f}%"
                        )
                    st.write("\n".join(perf_lines))

                    med_eval = meta.get("medium_eval", {})
                    if med_eval and med_eval.get("total", 0) > 0:
                        c_pct = med_eval["correct"] / med_eval["total"] * 100
                        h_pct = med_eval["predicted_high"] / med_eval["total"] * 100
                        st.caption(
                            f"ข้อสังเกต: ช่วงรายได้เป็นเกณฑ์แบ่งกลุ่มในชุดข้อมูล ไม่ใช่เงินเดือนเฉพาะบุคคล "
                            f"กลุ่มระดับกลาง (Medium) เป็นกลุ่มที่แบบจำลองทำนายคลาดเคลื่อนมากที่สุด "
                            f"(ทำนายถูก {c_pct:.1f}% และทำนายเป็นกลุ่มสูง {h_pct:.1f}%) "
                            f"จึงควรใช้ผลทำนายเพื่อประกอบการประเมินเบื้องต้นเท่านั้น"
                        )

st.divider()
ds_info = meta.get("dataset_info", {})
st.caption(
    f"แหล่งที่มาข้อมูล: {ds_info.get('source', 'The Global AI, ML, Data Science Salary (2020–2025) — Kaggle / ai-jobs.net')} | "
    f"ช่วงปีข้อมูล: {ds_info.get('year_min', year_min_all)}–{ds_info.get('year_max', year_max_all)} | "
    f"จำนวนรายการทั้งหมดหลังจัดเตรียม: {ds_info.get('n_records', len(df)):,} รายการ"
)
