import unittest

import numpy as np

from experiments.south_vietnam import aggregate_predictions, subset_shots, validation_roles


class SouthVietnamProtocolTest(unittest.TestCase):
    def rows(self):
        rows = []
        for region in ('VietNam/CaMau','VietNam/CanGio'):
            offset = 0 if region.endswith('CaMau') else 10000
            for split, count in (('train',40),('val',20),('test',10)):
                for i in range(count):
                    rows.append({'shot_number':str(offset+{'train':1,'val':100,'test':200}[split]+i),
                                 'split':split,'region':region,'component_id':region+'_'+str(i//4)})
        return rows

    def test_label_budgets_are_nested_and_never_use_validation_or_test(self):
        rows = self.rows()
        small = set(subset_shots(rows,.1,10042))
        medium = set(subset_shots(rows,.5,10042))
        full = set(subset_shots(rows,1.,10042))
        self.assertTrue(small < medium < full)
        self.assertEqual(full,{int(r['shot_number']) for r in rows if r['split']=='train'})
        self.assertEqual(len(small),8)
        self.assertNotEqual(small,set(subset_shots(rows,.1,10043)))

    def test_calibration_preserves_components_and_both_aois(self):
        rows = self.rows()
        roles,details = validation_roles(rows)
        self.assertEqual(set(roles),{r['shot_number'] for r in rows if r['split']=='val'})
        for region in details:
            self.assertGreater(details[region]['tune_shots'],0)
            self.assertGreater(details[region]['calibration_shots'],0)
        groups = {}
        for r in rows:
            if r['split']=='val':
                groups.setdefault(r['component_id'],set()).add(roles[r['shot_number']])
        self.assertTrue(all(len(values)==1 for values in groups.values()))

    def test_prediction_export_rejects_missing_repeated_pixels(self):
        reference = {'1':{'shot_number':'1','target_agbd':20.,'pixel_count':2,'aoi':'CaMau'}}
        with self.assertRaisesRegex(ValueError,'Changed target/pixel'):
            aggregate_predictions([1],[20.],[21.],reference,{'1'})
        rows = aggregate_predictions([1,1],[10.,30.],[15.,25.],reference,{'1'})
        self.assertEqual(rows[0]['prediction_agbd'],20.)
        with self.assertRaisesRegex(ValueError,'locked shot'):
            aggregate_predictions([1,1],[10.,30.],[15.,25.],reference,{'1','2'})


if __name__=='__main__':
    unittest.main()
