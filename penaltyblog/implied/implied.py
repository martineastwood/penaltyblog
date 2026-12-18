"""
This module provides improved functions for calculating implied odds using
type-safe dataclasses instead of dictionaries.
"""

import math
from typing import List, Optional, Union

import numpy as np
import numpy.typing as npt
from scipy import optimize

from .models import ImpliedMethod, ImpliedProbabilities, OddsFormat, OddsInput


def calculate_implied(
    odds: Union[List[float], List[str], OddsInput],
    method: Union[str, ImpliedMethod] = ImpliedMethod.MULTIPLICATIVE,
    odds_format: Union[str, OddsFormat] = OddsFormat.DECIMAL,
    market_names: Optional[List[str]] = None,
) -> ImpliedProbabilities:
    """
    Calculate implied probabilities from odds using the specified method.

    Parameters
    ----------
    odds : List[float] or List[str] or OddsInput
        The odds to convert to probabilities. Can be a list of values
        or an OddsInput object for more control.
    method : str or ImpliedMethod
        The method to use for calculating implied probabilities.
    odds_format : str or OddsFormat
        The format of the provided odds.
    market_names : List[str], optional
        Names for each market outcome.

    Returns
    -------
    ImpliedProbabilities
        Type-safe container with the calculated probabilities.

    Examples
    --------
    >>> import penaltyblog as pb
    >>> odds = [2.7, 2.3, 4.4]  # 1X2 market: Home, Draw, Away
    >>> result = pb.implied.calculate_implied(odds)
    >>> result.probabilities
    [0.35873804, 0.42112726, 0.2201347]
    >>> result.method
    ImpliedMethod.MULTIPLICATIVE
    >>> result.margin
    0.1362

    Using different odds formats:
    >>> american_odds = [+170, +130, +340]  # American odds
    >>> pb.implied.calculate_implied(
    ...     american_odds,
    ...     odds_format=OddsFormat.AMERICAN
    ... )

    >>> fractional_odds = ['7/4', '13/10', '7/2']  # Fractional odds
    >>> pb.implied.calculate_implied(
    ...     fractional_odds,
    ...     odds_format=OddsFormat.FRACTIONAL
    ... )
    """
    # Convert method to enum if string
    if isinstance(method, str):
        try:
            method = ImpliedMethod(method)
        except ValueError:
            raise ValueError(f"Unknown method: {method}")

    # Handle odds input
    if isinstance(odds, OddsInput):
        decimal_odds = odds.to_decimal()
        names = odds.market_names
    else:
        # Convert odds format to enum if string
        if isinstance(odds_format, str):
            try:
                odds_format = OddsFormat(odds_format)
            except ValueError:
                raise ValueError(f"Unknown odds format: {odds_format}")

        if isinstance(odds, list):
            odds_values: List[Union[float, str]]
            if all(isinstance(x, (int, float)) for x in odds):
                odds_values = [float(x) for x in odds]
            else:
                odds_values = [str(x) for x in odds]
        else:
            # This should not happen due to the isinstance check above
            raise TypeError(f"Expected list, got {type(odds)}")

        # Create OddsInput and convert to decimal
        odds_input = OddsInput(
            values=odds_values, format=odds_format, market_names=market_names
        )
        decimal_odds = odds_input.to_decimal()
        names = market_names

    # Call the appropriate method
    if method == ImpliedMethod.MULTIPLICATIVE:
        return _multiplicative(decimal_odds, names)
    elif method == ImpliedMethod.ADDITIVE:
        return _additive(decimal_odds, names)
    elif method == ImpliedMethod.POWER:
        return _power(decimal_odds, names)
    elif method == ImpliedMethod.SHIN:
        return _shin(decimal_odds, names)
    elif method == ImpliedMethod.DIFFERENTIAL_MARGIN_WEIGHTING:
        return _differential_margin_weighting(decimal_odds, names)
    elif method == ImpliedMethod.ODDS_RATIO:
        return _odds_ratio(decimal_odds, names)
    elif method == ImpliedMethod.LOGARITHMIC:
        return _logarithmic(decimal_odds, names)
    elif method == ImpliedMethod.BALANCED_BOOKS:
        return _balanced_books(decimal_odds, names)
    elif method == ImpliedMethod.JENSEN_SHANNON:
        return _jensen_shannon(decimal_odds, names)
    else:
        raise ValueError(f"Unsupported method: {method}")


# Implementation of underlying methods with improved return types
def _multiplicative(
    odds: List[float],
    market_names: Optional[List[str]] = None,
) -> ImpliedProbabilities:
    """
    Calculate implied probabilities using the multiplicative method.

    The multiplicative method computes the implied probabilities by
    dividing the inverted odds by their sum to normalize them.

    Parameters
    ----------
    odds : List[float]
        List of decimal odds for each outcome
    market_names : List[str], optional
        Names for each market outcome

    Returns
    -------
    ImpliedProbabilities
        Object containing the calculated probabilities and method metadata
    """
    odds_arr = np.array(odds, dtype=np.float64)
    inv_odds = 1.0 / odds_arr
    margin = float(np.sum(inv_odds) - 1)
    normalized = (inv_odds / np.sum(inv_odds)).tolist()

    return ImpliedProbabilities(
        probabilities=normalized,
        method=ImpliedMethod.MULTIPLICATIVE,
        margin=margin,
        market_names=market_names,
    )


def _additive(
    odds: List[float],
    market_names: Optional[List[str]] = None,
) -> ImpliedProbabilities:
    """
    Calculate implied probabilities using the additive method.

    The additive method removes an equal proportion from each
    odd to get the implied probabilities.

    Parameters
    ----------
    odds : List[float]
        List of decimal odds for each outcome
    market_names : List[str], optional
        Names for each market outcome

    Returns
    -------
    ImpliedProbabilities
        Object containing the calculated probabilities and method metadata
    """
    odds_arr = np.array(odds, dtype=np.float64)
    inv_odds = 1.0 / odds_arr
    margin = float(np.sum(inv_odds) - 1)
    normalized = (inv_odds + 1 / len(inv_odds) * (1 - np.sum(inv_odds))).tolist()

    return ImpliedProbabilities(
        probabilities=normalized,
        method=ImpliedMethod.ADDITIVE,
        margin=margin,
        market_names=market_names,
    )


def _power(
    odds: List[float],
    market_names: Optional[List[str]] = None,
) -> ImpliedProbabilities:
    """
    Calculate implied probabilities using the power method.

    The power method computes the implied probabilities by solving for the
    power coefficient that normalizes the inverse of the odds to sum to 1.0.

    Parameters
    ----------
    odds : List[float]
        List of decimal odds for each outcome
    market_names : List[str], optional
        Names for each market outcome

    Returns
    -------
    ImpliedProbabilities
        Object containing the calculated probabilities, method metadata,
        and the power coefficient 'k' in method_params
    """
    odds_arr = np.array(odds, dtype=np.float64)
    inv_odds = 1.0 / odds_arr
    margin = float(np.sum(inv_odds) - 1)

    def _power_func(k: float, inv_odds: np.ndarray) -> np.ndarray:
        implied = inv_odds**k
        return implied

    def _power_error(k: float, inv_odds: np.ndarray) -> float:
        implied = _power_func(k, inv_odds)
        return float(1 - np.sum(implied))

    k = float(optimize.ridder(_power_error, 0, 100, args=(inv_odds,)))
    normalized = _power_func(k, inv_odds).tolist()

    return ImpliedProbabilities(
        probabilities=normalized,
        method=ImpliedMethod.POWER,
        margin=margin,
        market_names=market_names,
        method_params={"k": k},
    )


def _shin(
    odds: List[float],
    market_names: Optional[List[str]] = None,
) -> ImpliedProbabilities:
    """
    Calculate implied probabilities using Shin's method (1992, 1993).

    Shin's method models the bookmaker's overround as being proportional to
    the sum of the square roots of the implied probabilities.

    Parameters
    ----------
    odds : List[float]
        List of decimal odds for each outcome
    market_names : List[str], optional
        Names for each market outcome

    Returns
    -------
    ImpliedProbabilities
        Object containing the calculated probabilities, method metadata,
        and the Shin 'z' parameter in method_params
    """
    odds_arr = np.array(odds, dtype=np.float64)
    inv_odds = 1.0 / odds_arr
    margin = float(np.sum(inv_odds) - 1)

    def _shin_func(z: float, inv_odds: np.ndarray) -> np.ndarray:
        implied = (
            (z**2 + 4 * (1 - z) * inv_odds**2 / np.sum(inv_odds)) ** 0.5 - z
        ) / (2 - 2 * z)
        return implied

    def _shin_error(z: float, inv_odds: np.ndarray) -> float:
        implied = _shin_func(z, inv_odds)
        return float(1 - np.sum(implied))

    z = float(optimize.ridder(_shin_error, 0, 100, args=(inv_odds,)))
    normalized = _shin_func(z, inv_odds).tolist()

    return ImpliedProbabilities(
        probabilities=normalized,
        method=ImpliedMethod.SHIN,
        margin=margin,
        market_names=market_names,
        method_params={"z": z},
    )


def _differential_margin_weighting(
    odds: List[float],
    market_names: Optional[List[str]] = None,
) -> ImpliedProbabilities:
    """
    Calculate implied probabilities using differential margin weighting.

    This method is based on Joseph Buchdahl's wisdom of the crowds approach,
    which distributes the overround proportionally to the odds.

    Parameters
    ----------
    odds : List[float]
        List of decimal odds for each outcome
    market_names : List[str], optional
        Names for each market outcome

    Returns
    -------
    ImpliedProbabilities
        Object containing the calculated probabilities and method metadata
    """
    odds_arr = np.array(odds, dtype=np.float64)
    inv_odds: npt.NDArray[np.float64] = 1.0 / odds_arr
    margin: float = float(np.sum(inv_odds) - 1)
    n_odds: int = len(odds_arr)
    fair_odds: npt.NDArray[np.float64] = (n_odds * odds_arr) / (
        n_odds - (margin * odds_arr)
    )
    normalized = (1 / fair_odds).tolist()

    return ImpliedProbabilities(
        probabilities=normalized,
        method=ImpliedMethod.DIFFERENTIAL_MARGIN_WEIGHTING,
        margin=margin,
        market_names=market_names,
    )


def _odds_ratio(
    odds: List[float],
    market_names: Optional[List[str]] = None,
) -> ImpliedProbabilities:
    """
    Calculate implied probabilities using Keith Cheung's odds ratio method.

    This method is discussed in Joseph Buchdahl's wisdom of the crowds.
    It models the relationship between true and implied probabilities
    using an odds ratio transformation.

    Parameters
    ----------
    odds : List[float]
        List of decimal odds for each outcome
    market_names : List[str], optional
        Names for each market outcome

    Returns
    -------
    ImpliedProbabilities
        Object containing the calculated probabilities, method metadata,
        and the odds ratio parameter 'c' in method_params
    """
    odds_arr = np.array(odds, dtype=np.float64)
    inv_odds: npt.NDArray[np.float64] = 1.0 / odds_arr
    margin: float = float(np.sum(inv_odds) - 1)

    def _or_func(
        c: float, inv_odds: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        y = inv_odds / (c + inv_odds - (c * inv_odds))
        return y

    def _or_error(c: float, inv_odds: npt.NDArray[np.float64]) -> float:
        implied = _or_func(c, inv_odds)
        return float(1 - np.sum(implied))

    c = float(optimize.ridder(_or_error, 0, 100, args=(inv_odds,)))
    normalized = _or_func(c, inv_odds).tolist()

    return ImpliedProbabilities(
        probabilities=normalized,
        method=ImpliedMethod.ODDS_RATIO,
        margin=margin,
        market_names=market_names,
        method_params={"c": c},
    )


def _logarithmic(
    odds: List[float],
    market_names: Optional[List[str]] = None,
) -> ImpliedProbabilities:
    """
    Logarithmic method for overround removal using an additive shift.

    This method operates in "log-odds" (logit) space. It assumes the
    bookmaker's margin is a constant value 'c' subtracted from the
    log-odds of each outcome. The solver finds the 'c' that makes the
    final probabilities sum to 1.0. This is a common and robust method.

    Parameters
    ----------
    odds : List[float]
        List of decimal odds for each outcome
    market_names : List[str], optional
        Names for each market outcome

    Returns
    -------
    ImpliedProbabilities
        Object containing the calculated probabilities, method metadata,
        and the odds ratio parameter 'c' in method_params
    """
    odds_arr = np.array(odds, dtype=np.float64)
    inv_odds = 1.0 / odds_arr
    margin = float(np.sum(inv_odds) - 1)

    # If there is no margin, no adjustment is needed.
    if np.isclose(margin, 0.0):
        return ImpliedProbabilities(
            probabilities=inv_odds.tolist(),
            method=ImpliedMethod.LOGARITHMIC,
            margin=margin,
            market_names=market_names,
            method_params={"c": 0.0},
        )

    probs = inv_odds
    probs_safe = np.clip(probs, 1e-15, 1 - 1e-15)
    log_odds = np.log(probs_safe / (1 - probs_safe))

    # Find the adjustment constant 'c' that makes probabilities sum to 1
    def _log_odds_error(c: float, log_odds: np.ndarray) -> float:
        adjusted_log_odds = log_odds - c
        # Convert back to probabilities using sigmoid function
        adjusted_probs = 1 / (1 + np.exp(-adjusted_log_odds))
        return float(np.sum(adjusted_probs) - 1)

    # For an overround market, 'c' will be positive.
    try:
        c = float(optimize.brentq(_log_odds_error, 0, 20.0, args=(log_odds,)))
    except ValueError:
        # Fallback for extreme cases or underround markets
        c = float(optimize.brentq(_log_odds_error, -20.0, 20.0, args=(log_odds,)))

    # Apply adjustment and convert back to probabilities
    adjusted_log_odds = log_odds - c
    normalized = (1 / (1 + np.exp(-adjusted_log_odds))).tolist()

    return ImpliedProbabilities(
        probabilities=normalized,
        method=ImpliedMethod.LOGARITHMIC,
        margin=margin,
        market_names=market_names,
        method_params={"c": c},
    )


def _devig_inputs(odds: List[float]) -> npt.NDArray[np.float64]:
    """Validate odds for the balanced-books and Jensen-Shannon models."""
    odds_arr = np.asarray(odds, dtype=np.float64)
    if len(odds_arr) < 2 or not np.all(np.isfinite(odds_arr) & (odds_arr > 1)):
        raise ValueError("At least two finite decimal odds greater than 1 are required")
    return odds_arr


def _balanced_books(
    odds: List[float], market_names: Optional[List[str]] = None
) -> ImpliedProbabilities:
    """
    Balanced-books method for overround removal.

    With inverse odds r_i, the model assumes r_i = (1 - z) p_i + z for every
    outcome, so the margin is spread as an equal flat amount across outcomes.
    Summing gives z = (sum(r_i) - 1) / (n - 1) and p_i = (r_i - z) / (1 - z).
    An outcome with r_i < z would get a negative probability, so a ValueError
    is raised rather than clipping it. Underrounds give a negative z and
    increase the implied probabilities.

    Parameters
    ----------
    odds : List[float]
        List of decimal odds for each outcome
    market_names : List[str], optional
        Names for each market outcome

    Returns
    -------
    ImpliedProbabilities
        Object containing the calculated probabilities, method metadata,
        and the parameter 'z' in method_params. 'z' can be read as the
        insider share only when it is non-negative.

    Raises
    ------
    ValueError
        If any outcome would get a negative probability.

    References
    ----------
    Fingleton, J. and Waldron, P. (1999). Optimal Determination of
    Bookmakers' Betting Odds: Theory and Tests. Trinity College Dublin
    Technical Paper 96/9, equations 22-23 with zero gross margin. See also
    Shin (1991, 1992, 1993) on insider betting.

    https://cran.r-project.org/web/packages/implied/vignettes/introduction.html
    """
    odds_arr = _devig_inputs(odds)
    n = len(odds_arr)
    inv_odds = 1.0 / odds_arr
    margin = float(np.sum(inv_odds) - 1)
    z = margin / (n - 1)
    # 1 - r_i = (odds_i - 1) / odds_i avoids cancellation near odds 1.
    deficits = (odds_arr - 1) / odds_arr
    total_deficit = np.sum(deficits)
    probabilities = (total_deficit - (n - 1) * deficits) / total_deficit
    if np.any(probabilities < 0):
        raise ValueError("Balanced-books model produces a negative probability")
    return ImpliedProbabilities(
        probabilities=probabilities.tolist(),
        method=ImpliedMethod.BALANCED_BOOKS,
        margin=margin,
        market_names=market_names,
        method_params={"z": z},
    )


def _js_phi(x: float) -> float:
    """Return (1 + x) log(1 + x) + (1 - x) log(1 - x) for 0 <= |x| <= 1."""
    x = min(abs(x), 1.0)
    # The even series avoids cancellation in the KL terms when x is small.
    if x < 0.01:
        x2 = x * x
        return x2 * (1 + x2 * (1 / 6 + x2 * (1 / 15 + x2 / 28)))
    if x == 1:
        return 2 * math.log(2)
    return (1 + x) * math.log1p(x) + (1 - x) * math.log1p(-x)


def _js_divergence(p: float, r: float) -> float:
    """Binary Jensen-Shannon divergence between Bernoulli(p) and Bernoulli(r)."""
    m = (p + r) / 2
    delta = abs(p - r) / 2
    return 0.5 * (m * _js_phi(delta / m) + (1 - m) * _js_phi(delta / (1 - m)))


def _jensen_shannon(
    odds: List[float], market_names: Optional[List[str]] = None
) -> ImpliedProbabilities:
    """
    Jensen-Shannon method for overround removal.

    Each outcome is treated as a yes/no event. For inverse odds r and fair
    probability p, let m = (p + r) / 2; the binary divergence is
    J = 0.5 KL(p || m) + 0.5 KL(r || m). The method finds the probabilities
    that sum to 1 while all sitting at the same distance sqrt(J) from their
    inverse odds. Underrounds increase the implied probabilities.

    Parameters
    ----------
    odds : List[float]
        List of decimal odds for each outcome
    market_names : List[str], optional
        Names for each market outcome

    Returns
    -------
    ImpliedProbabilities
        Object containing the calculated probabilities, method metadata,
        and the common Jensen-Shannon distance sqrt(J) (natural logarithms)
        as 'distance' in method_params

    Raises
    ------
    ValueError
        If an outcome reaches 0 or 1 before a common distance can make the
        probabilities sum to 1.

    References
    ----------
    Lin, J. (1991). Divergence measures based on the Shannon entropy. IEEE
    Transactions on Information Theory 37(1), 145-151.

    The betting method is attributed to Christopher D. Long in the implied
    vignette:
    https://cran.r-project.org/web/packages/implied/vignettes/introduction.html
    """
    inv_odds = 1.0 / _devig_inputs(odds)
    margin = float(np.sum(inv_odds) - 1)
    # Exact zero is deliberate: np.isclose would skip normalising margins below 1e-8.
    if margin == 0:
        probabilities = inv_odds.tolist()
        distance = 0.0
    else:
        boundary = 0.0 if margin > 0 else 1.0
        limit = min(math.sqrt(_js_divergence(boundary, float(r))) for r in inv_odds)
        tiny = np.nextafter(0.0, 1.0)

        def probabilities_at(distance: float) -> List[float]:
            if distance == 0:
                return inv_odds.tolist()
            result = []
            for r in inv_odds:
                r = float(r)
                if distance >= math.sqrt(_js_divergence(boundary, r)):
                    result.append(boundary)
                else:
                    lo, hi = sorted((boundary, r))
                    result.append(
                        float(
                            optimize.brentq(
                                lambda p: math.sqrt(_js_divergence(p, r)) - distance,
                                lo,
                                hi,
                                xtol=tiny,
                                rtol=1e-14,
                            )
                        )
                    )
            return result

        def error(distance: float) -> float:
            return math.fsum(probabilities_at(distance)) - 1

        endpoint = error(limit)
        if abs(endpoint) <= 1e-12:
            distance = limit
        elif endpoint * margin > 0:
            raise ValueError(
                "Jensen-Shannon model has no solution before a probability reaches a boundary"
            )
        else:
            distance = float(optimize.brentq(error, 0.0, limit, xtol=tiny, rtol=1e-14))
        probabilities = probabilities_at(distance)
    return ImpliedProbabilities(
        probabilities=probabilities,
        method=ImpliedMethod.JENSEN_SHANNON,
        margin=margin,
        market_names=market_names,
        method_params={"distance": distance},
    )
