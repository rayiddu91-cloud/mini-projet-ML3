"""Construction déterministe des features, audit et cible Olist."""
from pathlib import Path
import hashlib
import zipfile
import numpy as np
import pandas as pd

SOURCE = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
SHA256 = "967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784"
CUTOFF = pd.Timestamp("2018-06-01")
TEST_END = pd.Timestamp("2018-09-01")
OBS_END = pd.Timestamp("2018-10-01")
FOLDS = [("2017-06-01", "2017-09-01"), ("2017-09-01", "2018-01-01"), ("2018-01-01", "2018-06-01")]
SEED = 42

CATEGORICAL = ["customer_state", "main_category", "main_seller_state"]
BASE_NUM = [
    "promised_days", "purchase_month_sin", "purchase_month_cos", "purchase_weekday",
    "purchase_hour", "item_count", "product_count", "seller_count",
    "total_price", "total_freight", "freight_price_ratio",
    "mean_item_price", "max_item_price", "total_weight_g", "total_volume_cm3",
    "mean_product_photos", "mean_description_len", "same_state_share",
]
GEO_NUM = ["distance_mean_km", "distance_max_km", "distance_missing_share"]
ALL_FEATURES = BASE_NUM + GEO_NUM + CATEGORICAL

def load_raw(path):
    path = Path(path)
    archive_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if archive_hash != SHA256:
        raise ValueError("Archive différente de la version auditée. Vérifier la provenance et le SHA-256 avant d'utiliser une autre version.")
    with zipfile.ZipFile(path) as z:
        tables = {}
        for f in z.namelist():
            if f.endswith(".csv"):
                name = f.replace("olist_", "").replace("_dataset.csv", "").replace(".csv", "")
                tables[name] = pd.read_csv(z.open(f), low_memory=False)
    return tables, archive_hash

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = [np.radians(x) for x in (lat1, lon1, lat2, lon2)]
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371.0088*2*np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def make_features(t):
    orders = t["orders"][["order_id", "customer_id", "order_purchase_timestamp", "order_estimated_delivery_date"]].copy()
    orders["purchase"] = pd.to_datetime(orders.order_purchase_timestamp)
    orders["deadline"] = pd.to_datetime(orders.order_estimated_delivery_date).dt.normalize()
    cust = t["customers"][["customer_id","customer_zip_code_prefix","customer_state"]]
    seller = t["sellers"][["seller_id","seller_zip_code_prefix","seller_state"]]
    product = t["products"].copy()
    product["volume_cm3"] = product.product_length_cm * product.product_height_cm * product.product_width_cm
    product = product[["product_id","product_category_name","product_weight_g","volume_cm3","product_photos_qty","product_description_lenght"]]
    geo = t["geolocation"].drop_duplicates()
    geo = geo[geo.geolocation_lat.between(-34, 6) & geo.geolocation_lng.between(-74, -28)]
    geo = geo.groupby("geolocation_zip_code_prefix")[["geolocation_lat","geolocation_lng"]].median()
    # Une ligne par article; aucune information de livraison ni de paiement n'est jointe.
    items = t["order_items"][["order_id","order_item_id","product_id","seller_id","price","freight_value"]].copy()
    items = items.merge(product,on="product_id",how="left",validate="many_to_one").merge(seller,on="seller_id",how="left",validate="many_to_one")
    items = items.merge(orders[["order_id","customer_id"]], on="order_id",how="left",validate="many_to_one").merge(cust,on="customer_id",how="left",validate="many_to_one")
    for prefix in ["customer","seller"]:
        mapped = items[f"{prefix}_zip_code_prefix"].map(geo.geolocation_lat)
        items[f"{prefix}_lat"] = mapped
        items[f"{prefix}_lng"] = items[f"{prefix}_zip_code_prefix"].map(geo.geolocation_lng)
    items["distance_km"] = haversine(items.customer_lat,items.customer_lng,items.seller_lat,items.seller_lng)
    items["same_state"] = np.where(items.customer_state.notna() & items.seller_state.notna(), (items.customer_state==items.seller_state).astype(float), np.nan)
    items["distance_missing"] = items.distance_km.isna().astype(float)
    group = items.groupby("order_id",sort=False)
    agg = group.agg(item_count=("order_item_id","size"),product_count=("product_id","nunique"),seller_count=("seller_id","nunique"),
                    total_price=("price","sum"),total_freight=("freight_value","sum"),mean_item_price=("price","mean"),max_item_price=("price","max"),
                    mean_product_photos=("product_photos_qty","mean"),mean_description_len=("product_description_lenght","mean"),
                    same_state_share=("same_state","mean"),distance_mean_km=("distance_km","mean"),distance_max_km=("distance_km","max"),
                    distance_missing_share=("distance_missing","mean"))
    # min_count=1 préserve les valeurs manquantes quand tous les articles sont inconnus.
    agg["total_weight_g"] = group.product_weight_g.sum(min_count=1)
    agg["total_volume_cm3"] = group.volume_cm3.sum(min_count=1)
    first = items.sort_values(["order_id","order_item_id"]).drop_duplicates("order_id").set_index("order_id")
    agg["main_category"] = first.product_category_name
    agg["main_seller_state"] = first.seller_state
    # Scope: commandes avec contenu de panier documenté; aucune sélection selon le statut final.
    frame = orders.merge(cust,on="customer_id",how="left",validate="many_to_one").merge(agg,on="order_id",how="inner",validate="one_to_one")
    frame["promised_days"] = (frame.deadline-frame.purchase.dt.normalize()).dt.days
    frame = frame.loc[frame.promised_days.ge(0) & frame.purchase.notna() & frame.deadline.notna()].copy()
    month = frame.purchase.dt.month
    frame["purchase_month_sin"] = np.sin(2*np.pi*(month-1)/12)
    frame["purchase_month_cos"] = np.cos(2*np.pi*(month-1)/12)
    frame["purchase_weekday"] = frame.purchase.dt.dayofweek
    frame["purchase_hour"] = frame.purchase.dt.hour
    frame["freight_price_ratio"] = frame.total_freight/frame.total_price.replace(0,np.nan)
    return frame[["order_id","purchase","deadline"]+ALL_FEATURES].sort_values(["purchase","order_id"]).reset_index(drop=True)

def attach_labels(frame, orders):
    """Appeler seulement après avoir sélectionné la période éligible.
    Une livraison enregistrée le jour annoncé est à l'heure.
    Si statut delivered sans date, ou date antérieure à la commande, cible indéterminée.
    """
    labels = orders[["order_id","order_status","order_delivered_customer_date"]].copy()
    labels["actual"] = pd.to_datetime(labels.order_delivered_customer_date,errors="coerce",format="mixed")
    joined = frame.merge(labels[["order_id","order_status","actual"]],on="order_id",how="left",validate="one_to_one")
    ambiguous=(joined.order_status.eq("delivered") & joined.actual.isna()) | (joined.actual.notna() & joined.actual.lt(joined.purchase))
    joined=joined.loc[~ambiguous].copy()
    joined["target"] = (joined.actual.isna() | joined.actual.dt.normalize().gt(joined.deadline)).astype(int)
    return joined.drop(columns=["order_status","actual"]).reset_index(drop=True)

def partitions(frame):
    dev=frame[(frame.purchase<CUTOFF)&(frame.deadline<CUTOFF)].copy()
    test=frame[(frame.purchase>=CUTOFF)&(frame.purchase<TEST_END)&(frame.deadline<OBS_END)].copy()
    return dev, test

def temporal_cv(dev):
    folds=[]
    for start,end in FOLDS:
        start,end=pd.Timestamp(start),pd.Timestamp(end)
        tr=np.flatnonzero((dev.purchase<start)&(dev.deadline<start))
        va=np.flatnonzero((dev.purchase>=start)&(dev.purchase<end)&(dev.deadline<end))
        assert len(tr)>0 and len(va)>0
        assert dev.iloc[tr].deadline.max()<dev.iloc[va].purchase.min()
        folds.append((tr,va))
    return folds

def audit(t, archive_hash, frame, dev, prospective_test):
    raw={}
    for name,df in t.items():
        raw[name]={"rows":len(df),"columns":len(df.columns),"exact_duplicates":int(df.duplicated().sum()),
                   "missing":{k:int(v) for k,v in df.isna().sum().items() if v}}
    return {"source":SOURCE,"archive_sha256":archive_hash,"raw_tables":raw,
            "orders_unique":int(t["orders"].order_id.nunique()),
            "orders_without_documented_items":int((~t["orders"].order_id.isin(t["order_items"].order_id)).sum()),
            "feature_eligible":len(frame),"development_rows":len(dev),"prospective_test_rows_pre_label":len(prospective_test),
            "development_positive":int(dev.target.sum()),"development_prevalence":float(dev.target.mean()),
            "development_feature_missing":{k:int(v) for k,v in dev[ALL_FEATURES].isna().sum().items() if v}}

def exclusions(t, frame, d0, t0, dev, test):
    """Entonnoir chiffré : lignes avant et après chaque règle, et taux de correspondance des jointures."""
    o=t["orders"]; g=t["geolocation"]; items=t["order_items"]; p=t["products"]
    dedup=g.drop_duplicates(); box=dedup[dedup.geolocation_lat.between(-34,6)&dedup.geolocation_lng.between(-74,-28)]
    prefixes=set(box.geolocation_zip_code_prefix)
    with_items=o.order_id.isin(items.order_id)
    outside=frame.loc[~frame.order_id.isin(d0.order_id)&~frame.order_id.isin(t0.order_id)]
    return {"orders_raw":len(o),"orders_without_items":int((~with_items).sum()),"orders_negative_or_missing_promise":int(with_items.sum()-len(frame)),"orders_eligible":len(frame),
        "outside_windows":len(outside),"outside_purchase_before_cutoff_deadline_after":int((outside.purchase<CUTOFF).sum()),"outside_other":int((outside.purchase>=CUTOFF).sum()),
        "development_pre_label":len(d0),"development_ambiguous":len(d0)-len(dev),"development_final":len(dev),
        "test_pre_label":len(t0),"test_ambiguous":len(t0)-len(test),"test_final":len(test),
        "geo_raw":len(g),"geo_after_dedup":len(dedup),"geo_after_envelope":len(box),"geo_prefixes":len(prefixes),
        "customer_zip_match_rate":float(t["customers"].customer_zip_code_prefix.isin(prefixes).mean()),"seller_zip_match_rate":float(t["sellers"].seller_zip_code_prefix.isin(prefixes).mean()),
        "items_product_match_rate":float(items.product_id.isin(p.product_id).mean()),"items_seller_match_rate":float(items.seller_id.isin(t["sellers"].seller_id).mean()),
        "price_non_positive":int((items.price<=0).sum()),"freight_zero":int((items.freight_value==0).sum()),"product_weight_zero":int((p.product_weight_g==0).sum())}
