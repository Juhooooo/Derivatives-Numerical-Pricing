import numpy as np


def fd_american_option(s, k, r, q, t, sigma, option_type, n, m):
    if option_type not in ("call", "put"):
        raise ValueError("invalid option")

    s_max = 4 * s
    ds = s_max / n
    dt = t / m
    grid = np.linspace(0, s_max, n + 1)
    # 주가와 시간 grid 생성

    if option_type == "call":
        payoff = np.maximum(grid - k, 0.0)
    else:
        payoff = np.maximum(k - grid, 0.0)
    # 만기 payoff 설정

    i = np.arange(1, n)
    a = 0.25 * dt * (sigma**2 * i**2 - (r - q) * i)
    b = -0.5 * dt * (sigma**2 * i**2 + r)
    c = 0.25 * dt * (sigma**2 * i**2 + (r - q) * i)
    # Crank-Nicolson 계수 계산

    lower = -a
    diag = 1 - b
    upper = -c
    value = payoff.copy()
    omega, tol, max_iter = 1.2, 1e-8, 10000
    # PSOR 완화계수와 수렴기준 설정

    for step in range(1, m + 1):
        previous = value.copy()

        if option_type == "call":
            left, right = 0.0, s_max - k
        else:
            left, right = k, 0.0
        # American option 경계조건 설정

        rhs = (
            a * previous[:-2]
            + (1 + b) * previous[1:-1]
            + c * previous[2:]
        )
        rhs[0] -= lower[0] * left
        rhs[-1] -= upper[-1] * right
        # Crank-Nicolson 우변 계산

        x = np.maximum(previous[1:-1], payoff[1:-1])

        for _ in range(max_iter):
            old = x.copy()

            for j in range(n - 1):
                left_part = 0.0 if j == 0 else lower[j] * x[j - 1]
                right_part = 0.0 if j == n - 2 else upper[j] * old[j + 1]
                gs = (rhs[j] - left_part - right_part) / diag[j]
                x[j] = max(
                    x[j] + omega * (gs - x[j]),
                    payoff[j + 1],
                )
                # SOR 갱신값과 조기행사 payoff 중 큰 값 선택

            if np.max(np.abs(x - old)) < tol:
                break

        value[0], value[-1] = left, right
        value[1:-1] = x

        if step == m:
            value_next_time = previous.copy()
        # 마지막 단계 직전 값을 theta 계산에 사용

    delta_grid = np.gradient(value, ds)
    gamma_grid = np.gradient(delta_grid, ds)
    # central difference로 delta와 gamma 계산

    price = np.interp(s, grid, value)
    delta = np.interp(s, grid, delta_grid)
    gamma = np.interp(s, grid, gamma_grid)
    theta = (np.interp(s, grid, value_next_time) - price) / dt
    # 현재 주가에서 가격과 Greeks 계산

    print(
        f"""
        price = {price:.6f}: 현재 American option의 가격
        delta = {delta:.6f}: 주가 변화에 대한 옵션 가격의 민감도
        gamma = {gamma:.6f}: 주가 변화에 대한 delta의 민감도
        theta = {theta:.6f}: 시간 경과에 대한 옵션 가격의 민감도
        """
    )

    return float(price), float(delta), float(gamma), float(theta)


fd_american_option(100, 105, 0.02, 0, 2, 0.2, "call", 100, 100)
