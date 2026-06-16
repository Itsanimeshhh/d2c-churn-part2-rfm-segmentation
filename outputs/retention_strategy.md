# Retention Strategy

Campaign budget: **INR 50,000**.

## Segment Logic
- **Steady Nurture**: 781 customers, churn rate 56.1%, avg monetary 941. Action: Educational content and routine product discovery; do not spend high retention budget.
- **Champions**: 400 customers, churn rate 10.2%, avg monetary 2429. Action: Protect experience: early access, replenishment reminders, VIP sampling, no broad discounts.
- **Loyal Customers**: 350 customers, churn rate 23.1%, avg monetary 1665. Action: Cross-sell into adjacent personal-care categories and reward with loyalty points.
- **Dormant**: 302 customers, churn rate 91.4%, avg monetary 0. Action: Low-cost reactivation first; suppress from expensive campaigns unless lifetime value was high.
- **Browsers To Convert**: 212 customers, churn rate 31.6%, avg monetary 775. Action: Cart recovery, recommendations from preferred category, and urgency messaging.
- **Discount-Sensitive**: 134 customers, churn rate 56.0%, avg monetary 773. Action: Use capped offers, bundles, and minimum-order thresholds; avoid escalating coupon depth.
- **Service-Recovery Needed**: 125 customers, churn rate 59.2%, avg monetary 898. Action: Support callback, apology flow, replacement/refund resolution before marketing.
- **At-Risk Repeat Buyers**: 96 customers, churn rate 78.1%, avg monetary 1686. Action: Win-back sequence with replenishment timing, social proof, and a modest margin-safe offer.

## Budget Priority
Prioritize the top-scored 400 customers in `outputs/campaign_priority_list.csv`, with first attention to at-risk repeat buyers, service-recovery cases, and high-value champions showing early disengagement. Keep a control group and cap offer cost by customer value.

## Non-RFM Signals Used
Support ticket volume/negative rate, return rate, web/app sessions, cart adds, campaign clicks, category diversity, ratings, and discount usage are included so the strategy does not rely only on past order value.