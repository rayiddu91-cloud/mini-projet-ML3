import unittest
import numpy as np
import pandas as pd
from src.run import original_name, pick_median
from src.data import attach_labels, temporal_cv, haversine, ALL_FEATURES, partitions, CUTOFF
class TestProtocol(unittest.TestCase):
    def test_label_deadline_and_missing(self):
        date=pd.Timestamp("2018-01-01 08:00")
        frame=pd.DataFrame({"order_id":["a","b","c","d","e"],"purchase":[date]*5,"deadline":[pd.Timestamp("2018-01-10")]*5})
        orders=pd.DataFrame({"order_id":["a","b","c","d","e"],"order_status":["delivered","delivered","canceled","delivered","delivered"],"order_delivered_customer_date":["2018-01-10 23:59","2018-01-11",None,None,"2017-12-01"]})
        y=attach_labels(frame,orders)
        self.assertEqual(y.order_id.tolist(),["a","b","c"])
        self.assertEqual(y.target.tolist(),[0,1,1])
    def test_geography(self):
        self.assertAlmostEqual(float(haversine(0,0,0,0)),0)
        self.assertAlmostEqual(float(haversine(0,0,0,1)),111.195,places=2)
    def test_partitions(self):
        df=pd.DataFrame({"purchase":pd.to_datetime(["2018-05-01","2018-05-20","2018-06-01","2018-08-31","2018-09-01"]),"deadline":pd.to_datetime(["2018-05-10","2018-06-05","2018-06-10","2018-10-03","2018-09-10"])})
        d,t=partitions(df)
        self.assertEqual(len(d),1); self.assertEqual(len(t),1)
        self.assertTrue((d.deadline<CUTOFF).all())
    def test_no_prohibited_feature(self):
        for c in ["order_status","target","actual","order_delivered_customer_date","order_delivered_carrier_date","order_approved_at","review_score","order_id"]:
            self.assertNotIn(c,ALL_FEATURES)
    def test_shap_helpers(self):
        self.assertEqual(original_name("customer_state_SP"),"customer_state")
        self.assertEqual(original_name("missingindicator_distance_mean_km"),"distance_mean_km")
        ids=np.array(["d","c","b","a"]); p=np.array([.1,.2,.2+1e-9,.4])
        self.assertEqual(pick_median([0,1,2,3],p,ids),2)
if __name__=="__main__": unittest.main()
