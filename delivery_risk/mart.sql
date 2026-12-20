-- Aggregate line items before joining. Represent BRL as integer centavos.
WITH basket AS (
    SELECT i.order_id,
           COUNT(*) AS items,
           COUNT(DISTINCT i.seller_id) AS sellers,
           CASE WHEN COUNT(DISTINCT i.seller_id)=1 THEN MIN(i.seller_id) ELSE 'multi' END AS shop,
           CASE WHEN COUNT(DISTINCT s.seller_state)=1 THEN MIN(s.seller_state) ELSE 'multi' END AS origin,
           SUM(CAST(ROUND(i.price*100) AS INTEGER)) AS goods,
           SUM(CAST(ROUND(i.freight_value*100) AS INTEGER)) AS freight,
           SUM(p.product_weight_g) AS grams,
           SUM(p.product_height_cm*p.product_length_cm*p.product_width_cm) AS volume
    FROM items i
    JOIN sellers s USING(seller_id)
    JOIN products p USING(product_id)
    GROUP BY i.order_id
)
SELECT o.order_id, o.order_purchase_timestamp AS purchased,
       o.order_approved_at AS approved, date(o.order_estimated_delivery_date) AS due,
       o.order_status AS status, o.order_delivered_customer_date AS received,
       c.customer_state AS state, b.origin, b.shop, b.sellers, b.items,
       b.goods, b.freight, b.grams, b.volume
FROM orders o
JOIN customers c USING(customer_id)
LEFT JOIN basket b USING(order_id)
ORDER BY purchased, o.order_id;
