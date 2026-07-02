# =============================================================================
# app.py — TalentPulse AI (Phiên bản có dấu đầy đủ)
# =============================================================================

import streamlit as st
import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from groq import Groq
import os
import numpy as np

# ==========================================
# 1. THIẾT LẬP TRANG
# ==========================================
os.environ["MOTHERDUCK_TOKEN"] = st.secrets["MOTHERDUCK_TOKEN"]
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

st.set_page_config(
    page_title="TalentPulse AI",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# CSS (giữ nguyên)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');

.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
h1, h2, h3, h4   { font-family: 'Manrope', sans-serif !important; }
body              { font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #c3c6d7; }
[data-testid="stSidebar"] .stRadio > label { display: none; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    font-weight: 500;
    color: #434655;
    padding: 10px 16px;
    border-radius: 8px;
    cursor: pointer;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover { background: #eff4ff; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label[data-baseweb="radio"] { background: #d3e4fe; color: #004ac6; font-weight: 600; }

[data-testid="metric-container"] {
    background: #ffffff; border: 1px solid #c3c6d7; border-radius: 12px; padding: 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.04);
}
[data-testid="metric-container"] label { font-family: 'JetBrains Mono', monospace !important; font-size: 11px; color: #737686; text-transform: uppercase; letter-spacing: .05em; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { font-family: 'Manrope', sans-serif !important; font-size: 26px; font-weight: 700; color: #0b1c30; }

.powered-badge {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 5px 14px; background: #d3e4fe; border: 1px solid #c3c6d7;
    border-radius: 999px; font-family: 'JetBrains Mono', monospace;
    font-size: 10px; letter-spacing: .08em; color: #434655; margin-bottom: 12px;
}
.powered-badge .badge-groq { font-size: 12px; font-weight: 800; color: #004ac6; letter-spacing: .04em; }
.powered-badge .badge-dot  { width: 4px; height: 4px; background: #004ac6; border-radius: 50%; display: inline-block; }
.powered-badge .badge-llama { font-size: 12px; font-weight: 700; color: #0b1c30; }

.stButton>button { border-radius: 8px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. TẢI DỮ LIỆU
# ==========================================
@st.cache_data(ttl=300)
def load_data():

    con = duckdb.connect("md:")

    query = """
        SELECT *
        FROM BRONZE.main_gold.employee_attrition_prediction
    """

    df = con.execute(query).df()

    if df.empty:
        st.error("Bảng employee_attrition_prediction không có dữ liệu.")
        st.stop()

    df.columns = [c.strip() for c in df.columns]

    if "predicted_probability" in df.columns:
        df["StressLevel"] = (
            df["predicted_probability"] * 100
        ).round(0).astype(int)

    if "OvertimeHours" not in df.columns:
        if "overtime_hours" in df.columns:
            df["OvertimeHours"] = df["overtime_hours"]
        else:
            df["OvertimeHours"] = 0

    return df

df_hr = load_data()
def get_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


employee_col = get_col(df_hr, ["employee_id", "EmployeeID", "emp_id"])
attrition_col = get_col(df_hr, ["Attrition", "attrition", "is_attrition", "left_company", "actual_attrition"])
prob_col = get_col(df_hr, ["predicted_probability", "attrition_probability", "probability"])
risk_col = get_col(df_hr, ["risk_level", "RiskLevel"])
dept_col = get_col(df_hr, ["department", "Department"])
job_col = get_col(df_hr, ["job_level", "JobLevel"])
name_col = get_col(df_hr, ["persona_name", "employee_name", "name"])


if employee_col:
    total_rows = len(df_hr)
    total_employees = df_hr[employee_col].nunique()
else:
    total_rows = len(df_hr)
    total_employees = len(df_hr)


# Nếu bảng có nhiều dòng cho cùng 1 nhân viên, lấy 1 dòng đại diện mới nhất
sort_candidates = ["prediction_date", "prediction_time", "created_at", "updated_at", "run_date"]
sort_col = get_col(df_hr, sort_candidates)

if employee_col and sort_col:
    df_employee = (
        df_hr.sort_values(sort_col)
        .drop_duplicates(subset=[employee_col], keep="last")
        .copy()
    )
elif employee_col:
    df_employee = df_hr.drop_duplicates(subset=[employee_col], keep="last").copy()
else:
    df_employee = df_hr.copy()

# ==========================================
# 3. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("""
    <h2 style='color:#004ac6;font-family:Manrope,sans-serif;font-size:20px;font-weight:800;margin-bottom:2px;'>TalentPulse AI</h2>
    <p style='font-family:JetBrains Mono,monospace;font-size:10px;color:#737686;text-transform:uppercase;letter-spacing:.1em;margin-bottom:16px;'>Trí tuệ Nhân sự</p>
    """, unsafe_allow_html=True)

    # st.button("Phân tích mới", type="primary", use_container_width=True)
    # st.markdown("---")

    menu_selection = st.radio(
        "Menu",
        ["Bảng điều khiển điều hành", "Bảng điều khiển rủi ro", "Trò chuyện AI"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.caption("Giám đốc nhân sự: Elena Vance")

# ==========================================
# 4. MÀN HÌNH 1: BẢNG ĐIỀU KHIỂN ĐIỀU HÀNH
# ==========================================
if menu_selection == "Bảng điều khiển điều hành":
    st.markdown("## Bảng điều khiển điều hành")
    st.caption("Số liệu sức khỏe tổ chức và thông tin chi tiết về giữ chân nhân tài theo thời gian thực.")

    col1, col2, col3 = st.columns(3)
    if attrition_col:
        left_count = int(df_employee[attrition_col].sum())
        active_count = int(len(df_employee) - left_count)
        attrition_rate = left_count / len(df_employee) * 100
    else:
        high_risk_count = int((df_employee[prob_col] >= 0.5).sum()) if prob_col else 0
        active_count = int(len(df_employee) - high_risk_count)
        left_count = high_risk_count
        attrition_rate = high_risk_count / len(df_employee) * 100

    satisfaction_col = get_col(df_employee, ["satisfaction_score", "SatisfactionScore"])

    col1.metric("Tổng số nhân viên", f"{total_employees:,}")
    col2.metric("Tỷ lệ nghỉ việc / rủi ro", f"{attrition_rate:.1f}%")
    if satisfaction_col:
        col3.metric("Điểm hài lòng TB", f"{df_employee[satisfaction_col].mean():.2f}/10")
    else:
        col3.metric("Tổng số dòng dữ liệu", f"{total_rows:,}")

    st.markdown("<br>", unsafe_allow_html=True)

    col_retention, col_job_level = st.columns([4, 6])

    with col_retention:
        st.markdown("#### Tỷ lệ giữ chân nhân viên")
        st.caption("Tỷ lệ lực lượng lao động đang làm việc so với đã nghỉ")

        fig_donut = go.Figure(data=[go.Pie(
            labels=["Đang làm việc", "Đã nghỉ việc"],
            values=[active_count, left_count],
            hole=.7,
            marker_colors=["#004ac6", "#d3e4fe"],
            textinfo="none"
        )])
        retention_rate = active_count / len(df_employee) * 100

        fig_donut.update_layout(
            annotations=[
                dict(
                    text=f"{retention_rate:.1f}%<br><span style='font-size:13px;color:#737686'>Giữ chân</span>",
                    x=0.5,
                    y=0.5,
                    font_size=22,
                    font_color="#004ac6",
                    showarrow=False
                )
            ],
            margin=dict(l=0, r=0, t=20, b=0),
            height=260,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

        sub_c1, sub_c2 = st.columns(2)
        sub_c1.info(f"**Đang làm việc / rủi ro thấp:** {active_count:,}")
        sub_c2.error(f"**Đã nghỉ việc / rủi ro cao:** {left_count:,}")

    with col_job_level:
        st.markdown("#### Tỷ lệ nghỉ việc theo cấp độ")
        st.caption("Phân tích sự hao hụt nhân sự qua các cấp bậc thâm niên")

        if job_col and attrition_col:
            job_data = (
                df_employee.groupby(job_col)[attrition_col]
                .mean()
                .mul(100)
                .reset_index()
                .rename(columns={job_col: "Cấp độ", attrition_col: "Tỷ lệ (%)"})
            )
        elif job_col and prob_col:
            job_data = (
                df_employee.groupby(job_col)[prob_col]
                .mean()
                .mul(100)
                .reset_index()
                .rename(columns={job_col: "Cấp độ", prob_col: "Tỷ lệ (%)"})
            )
        else:
            job_data = pd.DataFrame({"Cấp độ": [], "Tỷ lệ (%)": []})
        fig_bar = px.bar(job_data, x="Cấp độ", y="Tỷ lệ (%)", text="Tỷ lệ (%)", color_discrete_sequence=["#004ac6"])
        fig_bar.update_traces(textposition="outside", textfont=dict(family="JetBrains Mono", size=12))
        fig_bar.update_layout(margin=dict(l=0, r=0, t=24, b=0), height=260, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
        st.error("⚠️ Cảnh báo: Tỷ lệ nghỉ việc cấp sơ cấp tăng 3% trong tháng này")

    st.markdown("<br>", unsafe_allow_html=True)

    col_dept, col_ai_insight = st.columns([7, 3])
    with col_dept:
        st.markdown("#### Sức khỏe nhân sự theo phòng ban")
        dept_data = pd.DataFrame({
            "Phòng ban": ["Kỹ thuật", "Marketing", "Kinh doanh"],
            "Điểm": [8.2, 7.4, 6.8]
        }).sort_values("Điểm")
        fig_dept = px.bar(dept_data, x="Điểm", y="Phòng ban", orientation="h", text="Điểm",
                          color_discrete_sequence=["#004ac6"])
        fig_dept.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=200, xaxis_range=[0, 10], xaxis_title=None,
                               yaxis_title=None)
        st.plotly_chart(fig_dept, use_container_width=True, config={"displayModeBar": False})

    with col_ai_insight:
        st.success("""
        **🧠 Phân tích giữ chân từ AI**  
        "Tỷ lệ rời bỏ cao ở đội ngũ Kỹ thuật cấp trung có liên quan đến thay đổi chính sách làm việc từ xa trong Quý 2. Đề xuất thực hiện khảo sát gắn kết 1:1."
        """)
        st.button("Hỏi TalentPulse AI", use_container_width=True)

# ==========================================
# 5. MÀN HÌNH 2: BẢNG ĐIỀU KHIỂN RỦI RO
# ==========================================
elif menu_selection == "Bảng điều khiển rủi ro":
    st.markdown("## Bảng điều khiển & Phân tích rủi ro")

    st.markdown("### Tham số rủi ro")
    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        risk_threshold = st.slider(

            "Ngưỡng xác suất nghỉ việc (%)",

            0,

            100,

            70

        )
    with col_f2:

        if dept_col:

            dept_list = ["Tất cả"] + sorted(df_employee[dept_col].dropna().unique())

            selected_dept = st.selectbox(
                "Phòng ban",
                dept_list
            )

            if selected_dept == "Tất cả":
                df_filtered = df_employee.copy()
            else:
                df_filtered = df_employee[
                    df_employee[dept_col] == selected_dept
                    ].copy()

        else:

            selected_dept = "Tất cả"
            df_filtered = df_employee.copy()

    col_chart, col_ai = st.columns([7, 3])
    with col_chart:

        st.markdown("#### Phân bố mức độ rủi ro nghỉ việc")

        if risk_col:

            risk_summary = (
                df_filtered
                .groupby(risk_col)
                .size()
                .reset_index(name="Số nhân viên")
            )

        else:

            df_filtered = df_filtered.copy()

            df_filtered["risk_group"] = pd.cut(
                df_filtered[prob_col],
                bins=[0, 0.4, 0.7, 1],
                labels=[
                    "Low Risk",
                    "Medium Risk",
                    "High Risk"
                ],
                include_lowest=True
            )

            risk_summary = (
                df_filtered
                .groupby("risk_group")
                .size()
                .reset_index(name="Số nhân viên")
            )

            risk_col = "risk_group"

        fig_risk = px.bar(

            risk_summary,

            x=risk_col,

            y="Số nhân viên",

            color=risk_col,

            text="Số nhân viên",

            color_discrete_map={

                "Low Risk": "#2E86DE",

                "Medium Risk": "#F39C12",

                "High Risk": "#E74C3C"

            },

            height=380

        )

        fig_risk.update_layout(

            xaxis_title="Mức độ rủi ro",

            yaxis_title="Số nhân viên",

            margin=dict(l=0, r=0, t=10, b=0),

            showlegend=False

        )

        fig_risk.update_traces(

            textposition="outside"

        )

        st.plotly_chart(

            fig_risk,

            use_container_width=True,

            config={"displayModeBar": False}

        )

    with col_ai:
        st.markdown("#### 🤖 Nhận định rủi ro AI")
        df_filtered[prob_col] = pd.to_numeric(
            df_filtered[prob_col],
            errors="coerce"
        ).fillna(0)

        if df_filtered[prob_col].max() <= 1:
            threshold_value = risk_threshold / 100
        else:
            threshold_value = risk_threshold

        high_risk_count = int(
            (df_filtered[prob_col] >= threshold_value).sum()
        )

        st.metric(
            f"Nhân viên vượt ngưỡng {risk_threshold}%",
            f"{high_risk_count:,}"
        )

        if st.button("Tạo báo cáo hành động", use_container_width=True, type="primary"):
            prompt = f"Phân tích nhanh bằng tiếng Việt: Trong phòng {selected_dept}, có {high_risk_count} nhân viên căng thẳng vượt mức {risk_threshold}%. Đề xuất 2 hành động khẩn cấp dạng gạch đầu dòng."
            with st.spinner("Đang phân tích..."):
                chat = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama-3.1-8b-instant",
                )
                st.success("Hoàn thành!")
                st.write(chat.choices[0].message.content)

    st.markdown("---")
    st.markdown("#### Danh sách nhân viên rủi ro nghỉ việc cao")
    display_cols = [c for c in
                    ['employee_id', 'persona_name', 'department', 'job_level', 'predicted_probability', 'risk_level',
                     'top_risk_factors'] if c in df_filtered.columns]
    df_display = df_filtered.sort_values("predicted_probability",
                                         ascending=False) if "predicted_probability" in df_filtered.columns else df_filtered
    st.dataframe(df_display[display_cols].head(15), use_container_width=True, hide_index=True)

# ==========================================
# 6. MÀN HÌNH 3: TRÒ CHUYỆN AI (ĐÃ CÓ DẤU)
# ==========================================
elif menu_selection == "Trò chuyện AI":
    st.markdown("## Trò chuyện AI")
    st.caption("Hỏi đáp thông minh về dữ liệu nhân sự — hỗ trợ bởi Llama 3.1 (Groq).")

    st.markdown("""
    <div class="powered-badge">
        <span style="text-transform:uppercase;letter-spacing:.08em;font-size:10px;opacity:.75;">Cung cấp bởi</span>
        <span class="badge-groq">GROQ</span>
        <span class="badge-dot"></span>
        <span class="badge-llama">Llama 3.1</span>
    </div>
    """, unsafe_allow_html=True)

    # Khởi tạo session state
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    if "groq_history" not in st.session_state:
        st.session_state.groq_history = [{
            "role": "system",
            "content": "Bạn là TalentPulse AI — trợ lý phân tích nhân sự chuyên nghiệp. Luôn trả lời bằng tiếng Việt có dấu, rõ ràng, ngắn gọn và có tính hành động."
        }]

    # Lịch sử chat
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_input = st.chat_input("Hỏi AI về rủi ro nhân sự, dự báo, hoặc đề xuất hành động...")


    def find_employee_from_question(question, df):
        if not employee_col:
            return None, "Không tìm thấy cột employee_id trong bảng dữ liệu."

        question_lower = question.lower()

        matched_ids = [
            emp_id for emp_id in df[employee_col].astype(str).unique()
            if emp_id.lower() in question_lower
        ]

        if not matched_ids:
            return None, "Không tìm thấy employee_id trong câu hỏi."

        emp_id = matched_ids[0]
        emp_data = df[df[employee_col].astype(str) == emp_id]

        if emp_data.empty:
            return None, f"Không tìm thấy nhân viên {emp_id} trong bảng."

        if sort_col:
            emp_data = emp_data.sort_values(sort_col, ascending=False)

        return emp_data.head(5), None


    if user_input:
        st.session_state.chat_messages.append({"role": "user", "content": user_input})

        with st.chat_message("assistant"):
            try:
                emp_data, emp_error = find_employee_from_question(user_input, df_hr)

                if emp_data is not None:
                    context = emp_data.to_dict(orient="records")

                    prompt = f"""
    Bạn là TalentPulse AI — trợ lý phân tích nhân sự.

    Người dùng hỏi:
    {user_input}

    Dữ liệu thật lấy từ bảng employee_attrition_prediction:
    {context}

    Yêu cầu:
    - Trả lời bằng tiếng Việt có dấu.
    - Phân tích tình trạng nhân viên dựa trên dữ liệu.
    - Nếu có predicted_probability thì giải thích mức rủi ro nghỉ việc.
    - Nếu có top_risk_factors thì giải thích nguyên nhân chính.
    - Đề xuất hành động cụ thể cho quản lý nhân sự.
    - Không bịa dữ liệu ngoài phần được cung cấp.
    """
                else:
                    sample_summary = df_employee.head(20).to_dict(orient="records")

                    prompt = f"""
    Bạn là TalentPulse AI — trợ lý phân tích nhân sự.

    Người dùng hỏi:
    {user_input}

    Không xác định được employee_id cụ thể.
    Thông tin tổng quan dữ liệu:
    - Tổng số dòng: {total_rows}
    - Tổng số nhân viên duy nhất: {total_employees}
    - Các cột hiện có: {list(df_hr.columns)}
    - Một số dòng mẫu: {sample_summary}

    Lưu ý:
    {emp_error}

    Hãy trả lời bằng tiếng Việt. Nếu người dùng hỏi nhân viên cụ thể, hãy yêu cầu họ nhập đúng employee_id.
    """

                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[
                        {
                            "role": "system",
                            "content": "Bạn là trợ lý phân tích dữ liệu nhân sự. Chỉ trả lời dựa trên dữ liệu được cung cấp."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.3,
                    max_tokens=1024,
                )

                answer = response.choices[0].message.content

            except Exception as e:
                answer = f"Đã xảy ra lỗi khi gọi AI: {e}"

            st.markdown(answer)
            st.session_state.chat_messages.append({"role": "assistant", "content": answer})