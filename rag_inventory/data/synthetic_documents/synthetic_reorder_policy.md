# SYNTHETIC DOCUMENT - Inventory Reorder Policy

This document is synthetic demo content.

Stock status rules: an item with quantity 0 is marked out_of_stock. An item whose quantity is at or below its reorder_level is marked low_stock. All other items are in_stock.

Low stock items should be reordered within 3 business days. Out of stock items should be reordered within 1 business day. The default reorder quantity is twice the reorder_level.

Warehouse managers review the low_stock report every Monday morning.
