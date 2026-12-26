# SLA & Delay Escalation SOP (Synthetic Demo)

## Standard Delivery SLA Targets
Target end-to-end delivery time for hyperlocal orders is 35 minutes from order acceptance. Any order exceeding 42 minutes from acceptance is flagged as an SLA breach and logged automatically in the cluster operations dashboard.

## Preparation Delay Triggers
If a kitchen has not marked an order `READY_FOR_PICKUP` within 18 minutes of acceptance, send an automated merchant check-in alert. If three consecutive orders from the same vendor exceed 25 minutes of preparation time during one shift, temporarily throttle the store's radius by 1.5 km and notify the partner-support desk.

## Rider Unassigned Escalation
Orders without an assigned delivery partner after 6 minutes must be escalated to the cluster dispatch queue. During heavy rain or festival surges, incentive boost tier-1 activates automatically when open unassigned orders exceed 12% of active fleet capacity.
