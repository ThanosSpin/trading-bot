# Daily-only pyramiding

When final probability equals daily probability and the intraday probability is
explicitly unavailable, intraday inference is disabled, and the applied intraday
weight is zero, an existing position may qualify for an addition at its effective
BUY threshold. This applies to the pyramid eligibility check and the same-day
pyramid rebuy check. Flat entries and flat re-entries keep their existing rules.

The policy requires explicitly confirmed, fresh, positive price momentum with
a timestamped 45–90 minute reference. It obtains a separate Alpaca IEX minute-bar
price, with uncached Yahoo minute data as a fallback. Prices must be positive,
finite and timezone-aware, no more than 90 seconds old, and no more than five
seconds in the future. If neither source qualifies, the decision is HOLD. The
fresh price must remain above the momentum reference, within a 45–90 minute
window, and is used for the existing chasing check and position-cap calculation.

This policy changes eligibility only. The existing full-size confidence tier,
size reductions, cash limits, exposure limits, maximum additions, post-stop
lock, movement gate, participation checks and risk exits remain in effect.
No additional size reduction is introduced. Existing risk exits are evaluated
before the new confirmation. A usable intraday probability retains the ordinary
buffered pyramid threshold. Excluded model probabilities remain excluded.

The decision explanation contains `Daily-only pyramid eligibility` with the
threshold, fresh-price source and age. Rejections explain which confirmation
is missing. Set `DAILY_ONLY_PYRAMID_ENABLED = False` to restore ordinary buffered
pyramid eligibility. `DAILY_ONLY_PYRAMID_MAX_PRICE_AGE_SECONDS` defaults to 90.
This policy does not require retraining and does not change model artifacts.
