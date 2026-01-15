# app.py
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="DAP LR GD Explainer", layout="wide")

# ----------------------------
# Experiment 1: Linear Regression (y = theta x + b)
# ----------------------------
X = np.array([1.0, 2.0, 3.0])
y = np.array([4.0, 6.0, 8.0])
GOAL_THETA = 2.0
B = 2.0

def exp1_cost(theta: float) -> float:
    preds = theta * X + B
    errs = preds - y
    return (1 / (2 * len(X))) * float(np.sum(errs**2))

def exp1_step(theta: float, mode: str, lr: float, sgd_index: int) -> dict:
    if mode == "Batch":
        x_batch, y_batch = X, y
        indices = list(range(len(X)))
    elif mode == "Mini-Batch":
        indices = np.random.choice(len(X), 2, replace=False)
        x_batch, y_batch = X[indices], y[indices]
    else:  # SGD
        x_batch, y_batch = np.array([X[sgd_index]]), np.array([y[sgd_index]])
        indices = [sgd_index]

    m = len(x_batch)
    
    # Detailed calc string
    lines = []
    lines.append(f"--- STEP (Mode: {mode}) ---")
    lines.append("-" * 30)
    lines.append("Gradient Formula for one point: (Pred - Actual) * x")
    lines.append(f"Current Theta: {theta:.4f}")
    lines.append("-" * 30)

    grad_sum = 0.0
    for i in range(m):
        xi = x_batch[i]
        yi = y_batch[i]
        pred = theta * xi + B
        err = pred - yi
        g_i = err * xi
        grad_sum += g_i
        
        # Add point detail
        # Match visually: "Point (1.0, 2.0):"
        lines.append(f"Point ({xi}, {yi}) [Index {indices[i]}]:")
        lines.append(f"  Pred: {theta:.4f}*{xi} + {B} = {pred:.4f}")
        lines.append(f"  Err (Pred-y): {pred:.4f} - {yi} = {err:.4f}")
        lines.append(f"  Grad (Err*x): ({err:.4f}) * {xi} = {g_i:.4f}")

    lines.append("-" * 30)
    avg_grad = grad_sum / m
    new_theta = theta - lr * avg_grad

    lines.append(f"Avg Gradient: {grad_sum:.4f} / {m} = {avg_grad:.4f}")
    lines.append(f"New Theta   : {theta:.4f} - ({lr} * {avg_grad:.4f})")
    lines.append(f"            : {new_theta:.4f}")
    lines.append(f"Goal Theta  : {GOAL_THETA:.4f}")

    # Re-calculate vectorized for return values to ensure consistency
    preds = theta * x_batch + B
    errs = preds - y_batch
    cost = (1 / (2 * m)) * float(np.sum(errs**2))

    return {
        "theta": new_theta,
        "cost_batch": cost,
        "grad": avg_grad,
        "msg": "\n".join(lines),
        "indices": indices
    }

def exp1_plot(history: list[float], active_indices: list[int] = None):
    # history contains [start, ..., current]
    # We want to show the step from prev -> current if it exists
    current_theta = history[-1]
    prev_theta = history[-2] if len(history) >= 2 else current_theta

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Left: Model Update ---
    # Data
    # Base scatter for all points
    ax1.scatter(X, y, s=120, label="Data", color="blue", zorder=4, edgecolor="white")
    
    # Highlight active points if provided
    if active_indices is not None:
        ax1.scatter(X[active_indices], y[active_indices], s=200, facecolors='none', edgecolors='red', linewidth=3, label="Active Batch", zorder=5)

    x_line = np.linspace(0, 4, 200)

    # Goal line
    ax1.plot(x_line, GOAL_THETA * x_line + B, ":", color="gray", label="Goal (Min)", linewidth=2, alpha=0.6)

    # Start line (only if we have a previous step distinct from current, or just strictly based on history)
    # If it's the very first render, prev == current, so they overlap.
    if len(history) > 1:
        ax1.plot(x_line, prev_theta * x_line + B, "--", color="red", alpha=0.5, label="Start (Prev)", linewidth=2)
    
    # End/Current line
    ax1.plot(x_line, current_theta * x_line + B, "-", color="green", label="End (Current)", linewidth=2.5)

    step_count = len(history) - 1
    ax1.set_title(f"Model Update (Step {step_count})")
    ax1.set_xlabel("x"); ax1.set_ylabel("y")
    ax1.set_xlim(0, 4); ax1.set_ylim(0, 10)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    # --- Right: Gradient Descent Path ---
    theta_vals = np.linspace(0, 3.5, 300)
    cost_vals = [exp1_cost(t) for t in theta_vals]
    ax2.plot(theta_vals, cost_vals, color="gray", label="Cost Curve")

    # Plot path
    hist_costs = [exp1_cost(t) for t in history]
    # Draw line for path
    ax2.plot(history, hist_costs, "-", color="red", alpha=0.5, label="Path")
    # Draw points
    ax2.scatter(history[:-1], hist_costs[:-1], color="red", s=20, alpha=0.5)
    # Current point
    ax2.scatter([current_theta], [hist_costs[-1]], color="green", s=100, label="Current", zorder=5, edgecolor="white")
    
    # Goal
    goal_cost = exp1_cost(GOAL_THETA) # Should be 0 usually
    ax2.scatter([GOAL_THETA], [goal_cost], marker="*", s=250, color="gold", edgecolor="black", label="Goal (Min)", zorder=6)

    ax2.set_title("Gradient Descent Path")
    ax2.set_xlabel("θ"); ax2.set_ylabel("J(θ) (MSE)")
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    return fig

# ----------------------------
# Experiment 2: Complex Linear Regression (More Points)
# ----------------------------
np.random.seed(42)
X2 = np.linspace(0, 4, 30)
y2 = 2.0 * X2 + 2.0 + np.random.normal(0, 0.8, 30)
B2 = 2.0
# Optimal theta for y = theta*x + 2
GOAL_THETA_2 = float(np.sum(X2 * (y2 - B2)) / np.sum(X2**2))

def exp2_cost(theta: float) -> float:
    preds = theta * X2 + B2
    errs = preds - y2
    return (1 / (2 * len(X2))) * float(np.sum(errs**2))

def exp2_step(theta: float, mode: str, lr: float, sgd_index: int) -> dict:
    if mode == "Batch":
        x_batch, y_batch = X2, y2
        indices = list(range(len(X2)))
    elif mode == "Mini-Batch":
        indices = np.random.choice(len(X2), 5, replace=False)
        x_batch, y_batch = X2[indices], y2[indices]
    else:  # SGD
        # Ensure sgd_index is valid for X2's length
        if sgd_index >= len(X2): sgd_index = 0
        x_batch, y_batch = np.array([X2[sgd_index]]), np.array([y2[sgd_index]])
        indices = [sgd_index]

    m = len(x_batch)
    
    # Detailed calc string (truncated for very large batches)
    lines = []
    lines.append(f"--- STEP (Mode: {mode}) ---")
    lines.append("-" * 30)
    lines.append("Gradient Formula for one point: (Pred - Actual) * x")
    lines.append(f"Current Theta: {theta:.4f}")
    lines.append("-" * 30)

    grad_sum = 0.0
    for i in range(m):
        xi = x_batch[i]
        yi = y_batch[i]
        pred = theta * xi + B2
        err = pred - yi
        g_i = err * xi
        grad_sum += g_i
        
        if m <= 10:  # Only show details if batch is small
            lines.append(f"Point ({xi:.2f}, {yi:.2f}) [Idx {indices[i]}]:")
            lines.append(f"  Grad: ({err:.2f}) * {xi:.2f} = {g_i:.2f}")

    lines.append("-" * 30)
    avg_grad = grad_sum / m
    new_theta = theta - lr * avg_grad

    lines.append(f"Avg Gradient: {grad_sum:.4f} / {m} = {avg_grad:.4f}")
    lines.append(f"New Theta   : {theta:.4f} - ({lr} * {avg_grad:.4f})")
    lines.append(f"            : {new_theta:.4f}")
    lines.append(f"Goal Theta  : {GOAL_THETA_2:.4f}")

    # Re-calculate vectorized
    preds = theta * x_batch + B2
    errs = preds - y_batch
    cost = (1 / (2 * m)) * float(np.sum(errs**2))

    return {
        "theta": new_theta,
        "cost_batch": cost,
        "grad": avg_grad,
        "msg": "\n".join(lines),
        "indices": indices
    }

def exp2_plot(history: list[float], active_indices: list[int] = None):
    current_theta = history[-1]
    prev_theta = history[-2] if len(history) >= 2 else current_theta

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Left: Model Update ---
    ax1.scatter(X2, y2, s=50, label="Data", color="blue", zorder=4, alpha=0.6)
    
    if active_indices is not None:
        ax1.scatter(X2[active_indices], y2[active_indices], s=100, facecolors='none', edgecolors='red', linewidth=2, label="Active Batch", zorder=5)

    x_line = np.linspace(0, 4, 200)
    ax1.plot(x_line, GOAL_THETA_2 * x_line + B2, ":", color="gray", label="Goal (Best Fit)", linewidth=2, alpha=0.6)

    if len(history) > 1:
        ax1.plot(x_line, prev_theta * x_line + B2, "--", color="red", alpha=0.5, label="Start", linewidth=2)
    
    ax1.plot(x_line, current_theta * x_line + B2, "-", color="green", label="Current", linewidth=2.5)

    ax1.set_title(f"Model Update")
    ax1.set_xlim(0, 4); ax1.set_ylim(0, 12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    # --- Right: Gradient Descent Path ---
    theta_vals = np.linspace(0, 3.5, 300)
    cost_vals = [exp2_cost(t) for t in theta_vals]
    ax2.plot(theta_vals, cost_vals, color="gray", label="Cost Curve")

    hist_costs = [exp2_cost(t) for t in history]
    ax2.plot(history, hist_costs, "-", color="red", alpha=0.5)
    ax2.scatter(history[:-1], hist_costs[:-1], color="red", s=20, alpha=0.5)
    ax2.scatter([current_theta], [hist_costs[-1]], color="green", s=100, label="Current", zorder=5, edgecolor="white")
    
    goal_cost = exp2_cost(GOAL_THETA_2)
    ax2.scatter([GOAL_THETA_2], [goal_cost], marker="*", s=250, color="gold", edgecolor="black", label="Goal", zorder=6)

    ax2.set_title("Gradient Descent Path")
    ax2.set_xlabel("θ (Theta)"); ax2.set_ylabel("Cost J(θ)")
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    return fig

# ----------------------------
# Experiment 3: Non-convex landscape (Formerly Exp 2)
# J(θ) = θ^4 - 4θ^2 - 2θ + 10
# ----------------------------
def exp3_cost(theta: float) -> float:
    return float(theta**4 - 4*theta**2 - 2*theta + 10)

def exp3_grad(theta: float) -> float:
    return float(4*theta**3 - 8*theta - 2)

def exp3_step(theta: float, velocity: float, lr: float, momentum: float) -> dict:
    grad = exp3_grad(theta)
    new_velocity = momentum * velocity + grad
    new_theta = theta - lr * new_velocity
    
    return {
        "theta": new_theta,
        "velocity": new_velocity,
        "grad": grad
    }

def exp3_plot(theta: float, history: list[float]):
    fig = plt.figure(figsize=(10, 6))
    t = np.linspace(-2.5, 2.5, 500)
    plt.plot(t, [exp3_cost(v) for v in t])
    hc = [exp3_cost(v) for v in history]
    plt.plot(history, hc, "o--")
    plt.scatter([theta], [exp3_cost(theta)], s=150, zorder=5)
    plt.title("Non-Convex Cost Landscape")
    plt.xlabel("θ"); plt.ylabel("J(θ)")
    plt.grid(True)
    return fig

# ----------------------------
# UI
# ----------------------------
st.title("Linear Regression Gradient Descent Explainer")

def update_e1_start():
    val = st.session_state.e1_start
    st.session_state.e1_theta = val
    st.session_state.e1_history = [val]
    st.session_state.e1_steps = 0
    st.session_state.pop("e1_last", None)

def update_e2_start():
    val = st.session_state.e2_start
    st.session_state.e2_theta = val
    st.session_state.e2_history = [val]
    st.session_state.e2_steps = 0
    st.session_state.pop("e2_last", None)

def update_e3_start():
    val = st.session_state.e3_start
    st.session_state.e3_theta = val
    st.session_state.e3_history = [val]
    st.session_state.e3_steps = 0
    st.session_state.e3_velocity = 0.0
    st.session_state.pop("e3_last", None)

def on_e2_next_click():
    mode = st.session_state.e2_mode
    lr = st.session_state.e2_lr
    theta = st.session_state.e2_theta
    sgd_index = st.session_state.get("e2_sgd_index", 0)
    
    # Randomize if needed
    if mode == "Stochastic (SGD)" and st.session_state.get("e2_random_sgd", False):
        sgd_index = np.random.randint(0, 30)
        st.session_state.e2_sgd_index = sgd_index
        
    m = "Batch" if mode == "Batch" else ("Mini-Batch" if mode == "Mini-Batch" else "Stochastic")
    
    out = exp2_step(theta, m, lr, sgd_index)
    
    st.session_state.e2_theta = out["theta"]
    st.session_state.e2_history.append(out["theta"])
    st.session_state.e2_steps += 1
    st.session_state.e2_last = out

tab1, tab2, tab3 = st.tabs(["Exp 1: Intro (3 Points)", "Exp 2: Complex (Noisy)", "Exp 3: Local Minima"])

with tab1:

    if "e1_theta" not in st.session_state:
        st.session_state.e1_theta = 0.5
        st.session_state.e1_history = [0.5]
        st.session_state.e1_steps = 0

    colA, colB = st.columns([1, 2])

    with colA:
        mode = st.selectbox("Mode", ["Stochastic (SGD)", "Mini-Batch", "Batch"], key="e1_mode")
        lr = st.slider("Learning rate (α)", 0.01, 0.5, 0.1, 0.01, key="e1_lr")
        start_theta = st.slider("Start θ", 0.0, 3.5, float(st.session_state.e1_history[0]), 0.1, key="e1_start", on_change=update_e1_start)

        if mode == "Stochastic (SGD)":
            sgd_index = st.slider("SGD index (point)", 0, 2, 1, key="e1_sgd_index")
            st.caption("Note: Real SGD randomly selects a point at each step. Here, you manually select the point to see its effect.")
        else:
            sgd_index = 0

        c1, c2 = st.columns(2)
        if c1.button("Reset / Apply Start", width="stretch", key="e1_reset"):
            st.session_state.e1_theta = float(start_theta)
            st.session_state.e1_history = [float(start_theta)]
            st.session_state.e1_steps = 0
            st.session_state.pop("e1_last", None)

        if c2.button("Next Step", width="stretch", key="e1_next"):
            m = "Batch" if mode == "Batch" else ("Mini-Batch" if mode == "Mini-Batch" else "Stochastic")
            out = exp1_step(st.session_state.e1_theta, m, lr, sgd_index)
            st.session_state.e1_theta = out["theta"]
            st.session_state.e1_history.append(out["theta"])
            st.session_state.e1_steps += 1
            st.session_state.e1_last = out

        last = st.session_state.get("e1_last", None)
        st.write(f"Steps: {st.session_state.e1_steps}")
        st.write(f"Current θ: {st.session_state.e1_theta:.4f} (goal: {GOAL_THETA:.1f})")
        
        with st.expander("Show Gradient Formula"):
             st.markdown(r'''
             **Gradient Descent Update Rule:**
             $$
             \theta^{Next} = \theta - \eta \cdot \nabla_{\theta} J(\theta)
             $$
             Where the gradient of MSE (scaled by 1/2) is:
             $$
             \nabla_{\theta} J(\theta) = \frac{1}{m} \sum_{i=1}^{m} (\underbrace{\hat{y}^{(i)} - y^{(i)}}_{\text{Error}}) x^{(i)}
             $$
             
             *Note: The cost function $J(\theta)$ is often defined as $\frac{1}{2m} \sum (\hat{y}-y)^2$. The factor of $1/2$ is a mathematical convenience so that when we take the derivative (gradient), the exponent $2$ cancels out with the $1/2$.*
             ''')
        # Detailed msg is now shown below plot in colB


    with colB:
        last = st.session_state.get("e1_last", None)
        active_indices = last["indices"] if last else None
        
        fig = exp1_plot(st.session_state.e1_history, active_indices)
        st.pyplot(fig, clear_figure=True)
        
        if last:
             st.code(last["msg"])

with tab2:

    if "e2_theta" not in st.session_state:
        st.session_state.e2_theta = 0.5
        st.session_state.e2_history = [0.5]
        st.session_state.e2_steps = 0

    colA, colB = st.columns([1, 2])

    with colA:
        mode = st.selectbox("Mode", ["Stochastic (SGD)", "Mini-Batch", "Batch"], key="e2_mode")
        lr = st.slider("Learning rate (α)", 0.01, 0.5, 0.1, 0.01, key="e2_lr")
        start_theta = st.slider("Start θ", 0.0, 3.5, float(st.session_state.e2_history[0]), 0.1, key="e2_start", on_change=update_e2_start)

        if mode == "Stochastic (SGD)":
            # For X2 we have 30 points, allow selecting them
            sgd_index = st.slider("SGD index (point)", 0, 29, 0, key="e2_sgd_index")
            random_sgd = st.checkbox("Randomize SGD index on next step", value=True, key="e2_random_sgd")
        else:
            sgd_index = 0

        c1, c2 = st.columns(2)
        if c1.button("Reset / Apply Start", width="stretch", key="e2_reset"):
            st.session_state.e2_theta = float(start_theta)
            st.session_state.e2_history = [float(start_theta)]
            st.session_state.e2_steps = 0
            st.session_state.pop("e2_last", None)

        if c2.button("Next Step", width="stretch", key="e2_next", on_click=on_e2_next_click):
            pass

        last = st.session_state.get("e2_last", None)
        st.write(f"Steps: {st.session_state.e2_steps}")
        st.write(f"Current θ: {st.session_state.e2_theta:.4f} (goal: {GOAL_THETA_2:.1f})")
        
        with st.expander("Show Gradient Formula"):
             st.markdown(r'''
             **Gradient Descent Update Rule:**
             $$
             \theta_{new} = \theta_{old} - \eta \cdot \nabla_{\theta} J(\theta)
             $$
             Where the gradient of MSE (scaled by 1/2) is:
             $$
             \nabla_{\theta} J(\theta) = \frac{1}{m} \sum_{i=1}^{m} (\underbrace{\hat{y}^{(i)} - y^{(i)}}_{\text{Error}}) x^{(i)}
             $$
             
             *Note: The cost function $J(\theta)$ is often defined as $\frac{1}{2m} \sum (\hat{y}-y)^2$. The factor of $1/2$ is a mathematical convenience so that when we take the derivative (gradient), the exponent $2$ cancels out with the $1/2$.*
             ''')

    with colB:
        last = st.session_state.get("e2_last", None)
        active_indices = last["indices"] if last else None
        
        fig = exp2_plot(st.session_state.e2_history, active_indices)
        st.pyplot(fig, clear_figure=True)
        
        if last:
             st.code(last["msg"])

with tab3:
    st.subheader("Navigating from a Local minimum to the Global minimum")

    if "e3_theta" not in st.session_state:
        st.session_state.e3_theta = -2.0
        st.session_state.e3_history = [-2.0]
        st.session_state.e3_steps = 0
        st.session_state.e3_velocity = 0.0

    colA, colB = st.columns([1, 2])

    with colA:
        st.markdown("### Hyperparameters")
        lr = st.slider("Learning rate (α)", 0.01, 0.5, 0.05, 0.01, key="e3_lr")
        
        # Momentum
        momentum = st.slider("Momentum (β)", 0.0, 0.99, 0.0, 0.01, key="e3_mom", help="Accumulates past gradients to smooth updates and cross flat regions.")
        
        # Decay
        enable_decay = st.checkbox("Enable LR Decay (Step Decay)", value=False, key="e3_decay_on")
        if enable_decay:
            # Simple decay: alpha_t = alpha / (1 + decay * t) or alpha * (0.99^t)
            # Let's use a subtle exponential decay
            current_lr = lr * (0.98 ** st.session_state.e3_steps)
            st.caption(f"Effective LR: {current_lr:.5f} (Step {st.session_state.e3_steps})")
        else:
            current_lr = lr

        start_theta = st.slider("Starting θ", -2.5, 2.5, float(st.session_state.e3_history[0]), 0.1, key="e3_start", on_change=update_e3_start)
        
        st.markdown("### Concepts")
        st.info(f"**Momentum (β={momentum})**: Carries velocity from previous steps. Dampens oscillations and helps power through flat cost regions.")
        st.info("**Learning Rate Decay**: Gradually reduces the step size, allowing the model to settle into minima more precisely.")

        c1, c2 = st.columns(2)
        if c1.button("Reset", width="stretch", key="e3_reset"):
            st.session_state.e3_theta = float(start_theta)
            st.session_state.e3_history = [float(start_theta)]
            st.session_state.e3_steps = 0
            st.session_state.e3_velocity = 0.0
            st.session_state.pop("e3_last", None)

        if c2.button("Next Step", width="stretch", key="e3_next"):
            # Get current vel
            vel = st.session_state.get("e3_velocity", 0.0)
            
            # def exp3_step(theta: float, velocity: float, lr: float, momentum: float) -> dict:
            out = exp3_step(st.session_state.e3_theta, vel, current_lr, momentum)
            
            st.session_state.e3_theta = out["theta"]
            st.session_state.e3_velocity = out["velocity"]
            st.session_state.e3_history.append(out["theta"])
            st.session_state.e3_steps += 1
            st.session_state.e3_last = out

        last = st.session_state.get("e3_last", None)
        st.write(f"Steps: {st.session_state.e3_steps}")
        st.write(f"Current θ: {st.session_state.e3_theta:.4f}")
        st.write(f"Cost J(θ): {exp3_cost(st.session_state.e3_theta):.4f}")
        if last:
            st.write(f"Gradient: {last['grad']:.4f}")
            st.write(f"Velocity: {last['velocity']:.4f}")

        with st.expander("Show Momentum Update Formula"):
            st.markdown(r'''
            **Momentum Update Rule:**
            Instead of just using the gradient, we maintain a "velocity" $v$ that accumulates past gradients.
            
            1. **Update Velocity:**
            $$
            v_{t} = \beta \cdot v_{t-1} + \nabla_{\theta} J(\theta)
            $$
            *(where $\beta$ is the momentum term)*

            2. **Update Parameter:**
            $$
            \theta_{t} = \theta_{t-1} - \alpha \cdot v_{t}
            $$
            *(where $\alpha$ is the learning rate)*
            
            This allows the optimization to build up speed in consistent directions and "roll over" small local bumps.
            ''')

    with colB:
        fig = exp3_plot(st.session_state.e3_theta, st.session_state.e3_history)
        st.pyplot(fig, clear_figure=True)

