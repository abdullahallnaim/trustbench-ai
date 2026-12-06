"""Minimal adapter around upstream FancyUnbiasedRiskEstimator. See THIRD_PARTY_LURE.md.

The estimate method below is from jlko/active-testing, activetesting/risk_estimators.py,
blob 93b54a85a78509bda9dde81c604bac4642eb5b07 (MIT). Only base class adapted.
"""
import numpy as np
DEBUG_WEIGHTS = False


class RiskEstimator:
    def __init__(self, loss):
        self.loss = lambda predictions, observed: np.asarray(observed)

    def return_and_save(self, loss):
        return loss


class FancyUnbiasedRiskEstimator(RiskEstimator):
    def __init__(self, loss, dataset, *args):
        super().__init__(loss)
        self.N = len(dataset.test_idxs)

    def estimate(self, predictions, observed, acq_weights):

        l_i = self.loss(predictions, observed)
        N = self.N
        M = len(predictions)

        if M < N:
            m = np.arange(1, M+1)
            v = (
                1
                + (N-M)/(N-m) * (
                        1 / ((N-m+1) * acq_weights)
                        - 1
                        )
                )
        else:
            v = 1

        R = 1/M * (v * l_i).sum()

        if DEBUG_WEIGHTS:
            if isinstance(v, int):
                v = [v]
            with open('weights.csv', 'a') as f:
                data = str(list(v)).replace('[', '').replace(']', '')
                f.write(f'{len(v)}, {data}\n')

        return self.return_and_save(R)
