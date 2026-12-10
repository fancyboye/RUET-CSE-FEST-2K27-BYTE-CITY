"""Single source of truth for Night Watch Rule Language keywords (§2)."""

from __future__ import annotations

EVENT_TYPES: dict[str, str] = {
    "LOGIN": "login — The customer tried to log in, on a device, from a place; success says whether it worked.",
    "DEVICE_CHANGE": "device change — The customer moved the account from an old device to a new one.",
    "SIM_SWAP": "SIM swap — The customer's SIM card was replaced.",
    "PASSWORD_RESET": "password reset — The customer's password was reset, by a method such as SMS_OTP or CALL_CENTER.",
    "BENEFICIARY_ADD": "beneficiary add — The customer saved a new payee (beneficiary).",
    "TRANSFER": "transfer — Money sent from the customer's account to a payee account, at this bank or another, over a rail.",
    "MFS_CASHOUT": "MFS cash-out — Cash taken out of the customer's account through a mobile financial services agent.",
    "CARD_TXN": "card payment — A payment with the customer's card at a merchant, online or at a point of sale.",
    "BILL_PAY": "bill payment — A bill paid from the customer's account (electricity, gas, ...).",
    "SALARY_CREDIT": "salary credit — Salary paid into the customer's account.",
    "REMITTANCE_IN": "incoming remittance — Money sent into the customer's account from abroad.",
    "ANALYST_VERDICT": "analyst verdict — The bank's analysts' verdict (FRAUD or LEGIT) on an earlier event.",
}

EVENT_FIELDS: dict[str, str] = {
    "event.type": "The event type, one of the event types above.",
    "event.amount": "The amount in whole Taka (money events).",
    "event.account_id": "The customer's own account at the bank (money events).",
    "event.customer.id": "The customer.",
    "event.customer.segment": "The customer's segment: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY or GENERAL.",
    "event.customer.age_band": "The customer's age band: 18-25, 26-35, 36-45, 46-59 or 60+.",
    "event.customer.account_age_days": "Days since the customer's account was opened.",
    "event.customer.last_active_days": "Days since the customer was last active before tonight.",
    "event.customer.avg_monthly_out": "The customer's average monthly outgoing amount in Taka.",
    "event.customer.home_geo": "The customer's usual city or district.",
    "event.geo": "Where this event was made (transfer, MFS cash-out, login).",
    "event.device_id": "The device used (transfer, login, password reset).",
    "event.rail": "The transfer rail: NPSB, BEFTN, RTGS or INTERNAL.",
    "event.memo": "Free text the customer wrote on a transfer or MFS cash-out; may be absent or null.",
    "event.counterparty.account_id": "The payee's account (transfer).",
    "event.counterparty.bank": "The payee's bank (transfer).",
    "event.counterparty.name": "The payee's name (transfer).",
    "event.counterparty.first_seen": "The date this customer first paid this payee, or null if never (transfer).",
    "event.agent_id": "The MFS agent who paid the cash out.",
    "event.card_id": "The card used (card payment).",
    "event.merchant.id": "The merchant (card payment).",
    "event.merchant.category": "What the merchant sells, e.g. GROCERY (card payment).",
    "event.merchant.country": "The merchant's country, e.g. BD (card payment).",
    "event.entry_mode": "How the card was used: ONLINE or POS.",
    "event.biller_category": "What kind of bill, e.g. ELECTRICITY (bill payment).",
    "event.source": "Who paid the salary (salary credit).",
    "event.source_country": "Where the remittance came from (incoming remittance).",
    "event.success": "Whether the login worked (login).",
    "event.old_device_id": "The device before the change (device change).",
    "event.new_device_id": "The device after the change (device change).",
    "event.method": "How the password was reset, e.g. SMS_OTP or CALL_CENTER (password reset).",
    "event.beneficiary.account_id": "The account saved as a payee (beneficiary add).",
    "event.beneficiary.bank": "The saved payee's bank (beneficiary add).",
    "event.beneficiary.name": "The saved payee's name (beneficiary add).",
    "event.ref_seq": "The seq of the earlier event the verdict is about (analyst verdict).",
    "event.verdict": "FRAUD or LEGIT (analyst verdict).",
}

BUILTIN_FACTS: dict[str, str] = {
    "account.balance": "What the customer could still spend from account_id just before this event. Money-out events only.",
    "txn.hour": "The hour a clock in Dhaka showed when the event happened, 0-23. Money-out events only.",
    "txn.geo_is_home": "Whether geo is exactly customer.home_geo. Money-out events that carry a geo; missing on the others.",
    "txn.amount_pct_of_monthly_avg": "floor(amount * 100 / max(1, avg_monthly_out)). Money-out events only.",
    "counterparty.is_new": "Whether this is a transfer to a payee this customer has never paid before: first_seen is null. Transfers only; missing on every other event.",
    "counterparty.first_seen_days": "How many days ago, counted on a calendar in Dhaka, the customer first paid this payee. Missing if first_seen is null. Transfers only.",
    "counterparty.confirmed_fraud": "Whether the bank's analysts have confirmed this payee as a fraudster (a FRAUD verdict on an earlier transfer to it). Transfers only.",
    "counterparty.mins_since_beneficiary_add": "Full minutes that had passed, when this event happened, since this customer last added this payee as a beneficiary (beneficiary.account_id equal to counterparty.account_id). Missing if never. Transfers only.",
}

FEATURES: dict[str, str] = {
    "f.agents_90m": "Number of different values of event.agent_id among the earlier MFS cash-outs (MFS_CASHOUT) of the same account (account_id), whose time is in the 90 minutes before this event (both ends included). The current event also counts if it qualifies. 0 if none.",
    "f.bills_20m": "Number of earlier bill payments (BILL_PAY) of the same account (account_id), whose time is in the 20 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.card_30m": "Number of earlier card payments (CARD_TXN) of the same card (card_id), whose time is in the 30 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.card_cnt_5m": "Number of earlier card payments (CARD_TXN) of the same card (card_id), whose time is in the 5 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.card_count_10m": "Number of earlier card payments (CARD_TXN) of the same card (card_id), whose time is in the 10 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.card_max_120m": "Largest event.amount among the earlier card payments (CARD_TXN) of the same card (card_id), whose time is in the 120 minutes before this event (both ends included). The current event also counts if it qualifies. Missing if none.",
    "f.card_max_30m": "Largest event.amount among the earlier card payments (CARD_TXN) of the same card (card_id), whose time is in the 30 minutes before this event (both ends included). The current event does not count. Missing if none.",
    "f.card_txn_15m": "Number of earlier card payments (CARD_TXN) of the same card (card_id), whose time is in the 15 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.cash_count_60m": "Number of earlier MFS cash-outs (MFS_CASHOUT) of the same customer (customer.id), whose time is in the 60 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.cash_max_45m": "Largest event.amount among the earlier MFS cash-outs (MFS_CASHOUT) of the same account (account_id), whose time is in the 45 minutes before this event (both ends included). The current event does not count. Missing if none.",
    "f.cashouts_10m": "Number of earlier MFS cash-outs (MFS_CASHOUT) of the same account (account_id), whose time is in the 10 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.cp_senders_30m": "Number of different values of event.account_id among the earlier transfers (TRANSFER) of the same payee account (counterparty.account_id), whose time is in the 30 minutes before this event (both ends included). The current event also counts if it qualifies. 0 if none.",
    "f.cust_amt_60m": "Sum of event.amount over the earlier transfers or logins (TRANSFER, LOGIN) of the same customer (customer.id), whose time is in the 60 minutes before this event (both ends included); events without event.amount are skipped. The current event does not count. 0 if none.",
    "f.dev_big_60m": "Number of earlier transfers or MFS cash-outs (TRANSFER, MFS_CASHOUT) of the same device (device_id) whose event.amount is at least 10000, whose time is in the 60 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.dev_fail_30m": "Number of earlier logins (LOGIN) of the same device (device_id) whose event.success equals false, whose time is in the 30 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.dev_people_60m": "Number of different values of event.customer.id among the earlier logins or transfers (LOGIN, TRANSFER) of the same device (device_id), whose time is in the 60 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.devices_60m": "Number of different values of event.device_id among the earlier logins (LOGIN) of the same customer (customer.id), whose time is in the 60 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.failed_25m": "Number of earlier logins (LOGIN) of the same customer (customer.id) whose event.success equals false, whose time is in the 25 minutes before this event (both ends included). The current event does not count. 0 if none.",
    **{
        f"f.failed_logins_{n}m": (
            f"Number of earlier logins (LOGIN) of the same customer (customer.id) whose "
            f"event.success equals false, whose time is in the {n} minutes before this event "
            f"(both ends included). The current event does not count. 0 if none."
        )
        for n in (20, 30, 45, 60)
    },
    "f.last_memo": "The event.memo of the latest earlier event among the transfers (TRANSFER) of the same account (account_id). Missing if there is none, or if that event has no event.memo.",
    "f.last_out_memo": "The event.memo of the latest earlier event among the transfers or MFS cash-outs (TRANSFER, MFS_CASHOUT) of the same account (account_id). Missing if there is none, or if that event has no event.memo.",
    "f.last_reset_method": "The event.method of the latest earlier event among the password resets (PASSWORD_RESET) of the same customer (customer.id). Missing if there is none, or if that event has no event.method.",
    "f.mins_since_device_change": "Whole minutes, rounded down, from the latest earlier event among the device changes (DEVICE_CHANGE) of the same customer (customer.id) to this event. Missing if there is none.",
    "f.mins_since_fail": "Whole minutes, rounded down, from the latest earlier event among the logins (LOGIN) of the same customer (customer.id) whose event.success equals false to this event. Missing if there is none.",
    "f.mins_since_login": "Whole minutes, rounded down, from the latest earlier event among the logins (LOGIN) of the same customer (customer.id) whose event.success equals true to this event. Missing if there is none.",
    "f.mins_since_out": "Whole minutes, rounded down, from the latest earlier event among the transfers, MFS cash-outs, card payments or bill payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of the same account (account_id) to this event. Missing if there is none.",
    "f.mins_since_reset": "Whole minutes, rounded down, from the latest earlier event among the password resets (PASSWORD_RESET) of the same customer (customer.id) to this event. Missing if there is none.",
    "f.mins_since_sim_swap": "Whole minutes, rounded down, from the latest earlier event among the SIM swaps (SIM_SWAP) of the same customer (customer.id) to this event. Missing if there is none.",
    "f.new_device": "The event.new_device_id of the latest earlier event among the device changes (DEVICE_CHANGE) of the same customer (customer.id). Missing if there is none, or if that event has no event.new_device_id.",
    "f.out_cnt_60m": "Number of earlier transfers, MFS cash-outs, card payments or bill payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of the same account (account_id), whose time is in the 60 minutes before this event (both ends included). The current event does not count. 0 if none.",
    **{
        f"f.out_count_{n}m": (
            f"Number of earlier transfers, MFS cash-outs, card payments or bill payments "
            f"(TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of the same account (account_id), "
            f"whose time is in the {n} minutes before this event (both ends included). "
            f"The current event does not count. 0 if none."
        )
        for n in (10, 15, 20, 25, 30)
    },
    "f.out_new_sum_90m": "Sum of event.amount over the earlier transfers (TRANSFER) of the same account (account_id) whose event.counterparty.first_seen is missing or null, whose time is in the 90 minutes before this event (both ends included); events without event.amount are skipped. The current event does not count. 0 if none.",
    "f.out_sum_30m_inc": "Sum of event.amount over the earlier transfers, MFS cash-outs, card payments or bill payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of the same account (account_id), whose time is in the 30 minutes before this event (both ends included); events without event.amount are skipped. The current event also counts if it qualifies. 0 if none.",
    **{
        f"f.out_sum_{n}m": (
            f"Sum of event.amount over the earlier transfers, MFS cash-outs, card payments or "
            f"bill payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of the same account "
            f"(account_id), whose time is in the {n} minutes before this event (both ends "
            f"included); events without event.amount are skipped. The current event does not "
            f"count. 0 if none."
        )
        for n in (15, 30, 60, 90)
    },
    "f.payers_60m": "Number of different values of event.account_id among the earlier transfers (TRANSFER) of the same payee account (counterparty.account_id), whose time is in the 60 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.senders_15m": "Number of different values of event.account_id among the earlier transfers (TRANSFER) of the same payee account (counterparty.account_id), whose time is in the 15 minutes before this event (both ends included). The current event also counts if it qualifies. 0 if none.",
    "f.senders_to_cp_60m": "Number of different values of event.account_id among the earlier transfers (TRANSFER) of the same payee account (counterparty.account_id), whose time is in the 60 minutes before this event (both ends included). The current event also counts if it qualifies. 0 if none.",
    "f.small_card_10m": "Number of earlier card payments (CARD_TXN) of the same card (card_id) whose event.amount is at most 100, whose time is in the 10 minutes before this event (both ends included). The current event does not count. 0 if none.",
    "f.tr_max_60m": "Largest event.amount among the earlier transfers (TRANSFER) of the same account (account_id), whose time is in the 60 minutes before this event (both ends included). The current event does not count. Missing if none.",
}

OPERATORS: tuple[str, ...] = (
    "eq",
    "neq",
    "gt",
    "gte",
    "lt",
    "lte",
    "in",
    "not_in",
    "contains_any",
    "is_missing",
)

DECISIONS: tuple[str, ...] = ("APPROVE", "HOLD", "DECLINE")

REASON_CODES: tuple[str, ...] = (
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
)

READABLE_FACT_KEYS: frozenset[str] = frozenset(BUILTIN_FACTS) | frozenset(FEATURES)
ALL_KNOWN_KEYWORDS: frozenset[str] = (
    frozenset(EVENT_FIELDS) | frozenset(BUILTIN_FACTS) | frozenset(FEATURES)
)


def is_known_fact(name: str) -> bool:
    """Return True if *name* is defined in the Night Watch Keyword Table (§2)."""
    return name in ALL_KNOWN_KEYWORDS


def is_readable_fact(name: str) -> bool:
    """Return True if *name* is a built-in fact or f.* feature from §2 (excludes event.*)."""
    return name in READABLE_FACT_KEYS
