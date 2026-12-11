# code implemented from: https://github.com/intive-DataScience/tbats
import numpy as np
from sklearn.base import BaseEstimator
import numpy as np
import multiprocessing as actual_processing
import multiprocessing.dummy as dummy_processing
from pmdarima.arima import auto_arima
from scipy.optimize import minimize
import copy
from sklearn.linear_model import LinearRegression
import fractions
import multiprocessing
from .BATS import check_array, ExceptionHandler, find_box_cox_lambda, inv_boxcox, ArrayHelper, Model, ComponentMatrix, MatrixBuilderCache
from sklearn.utils.validation import column_or_1d as c1d
from sklearn.model_selection import ParameterGrid

class HarmonicsChoosingStrategy(object):

    def __init__(self, context, checking_range=None):
        self.checking_range = checking_range
        if checking_range is None:
            self.checking_range = multiprocessing.cpu_count()
        self.context = context

    def choose(self, y, components):
        if len(components.seasonal_periods) == 0:
            return np.asarray([])

        components = components.with_harmonics_as_ones()
        best_model = self.context.create_case(components).fit(y)

        max_harmonics = self.calculate_max(components.seasonal_periods)

        for season_index in range(0, len(components.seasonal_periods)):
            best_model = self.choose_for_season(
                season_index=season_index,
                max_harmonic=max_harmonics[season_index],
                best_model_so_far=best_model
            )
        return best_model.params.components.seasonal_harmonics

    def initial_harmonics_to_check(self, max_harmonic):
        first_harmonics_to_check = 6
        harmonic_to_check = np.min([max_harmonic, first_harmonics_to_check])
        parallel = np.max([self.checking_range, 3])
        range_max = harmonic_to_check + int(np.ceil(parallel / 2))
        range_max = np.max([range_max, 2 + parallel])
        range_max = np.min([range_max, max_harmonic + 1])
        return range(
            np.max([range_max - parallel, 2]),
            range_max
        )

    def next_harmonics_to_check(self, max_harmonic, previously_checked=None, chosen_harmonic=None):
        if previously_checked is None or len(previously_checked) == 0:
            return self.initial_harmonics_to_check(max_harmonic)
        if chosen_harmonic < max_harmonic and chosen_harmonic == np.max(previously_checked):
            # we have chosen the most complex model, we need to check even more complex ones
            return range(
                chosen_harmonic + 1,
                np.min([chosen_harmonic + self.checking_range, max_harmonic]) + 1
            )

        if chosen_harmonic > 2 and chosen_harmonic == np.min(previously_checked):
            # we have chosen the least complex model, we need to check even simpler models
            return range(
                np.max([2, chosen_harmonic - self.checking_range]),
                chosen_harmonic
            )
        if chosen_harmonic == 1 and np.min(previously_checked) > 2 and max_harmonic > 1:
            # we are still on the initial model, check simple models
            return range(
                np.max([2, np.min(previously_checked) - self.checking_range]),
                np.min(previously_checked)
            )
        return []

    def choose_for_season(self, season_index, max_harmonic, best_model_so_far):
        # assertion: best_model_so_far uses harmonics=1 for the seasonality being analysed
        if max_harmonic == 1:  # nothing to search
            return best_model_so_far

        best_model = best_model_so_far
        best_aic = np.inf
        previously_checked_harmonics = np.asarray([])
        harmonics_range = self.next_harmonics_to_check(max_harmonic)

        while len(harmonics_range) > 0:
            self._season_index = season_index
            self._y = best_model_so_far.y
            self._components = best_model_so_far.params.components
            with self.context.multiprocessing().Pool(processes=self.checking_range) as pool:
                models = pool.map(self._fit_model, harmonics_range)
                pool.close()
            for model in models:
                if model.aic < best_aic:
                    best_model = model
                    best_aic = model.aic
            chosen_harmonics = best_model.params.components.seasonal_harmonics[season_index]
            previously_checked_harmonics = np.concatenate([previously_checked_harmonics, harmonics_range])
            harmonics_range = self.next_harmonics_to_check(
                max_harmonic=max_harmonic,
                previously_checked=previously_checked_harmonics,
                chosen_harmonic=chosen_harmonics,
            )

        # cleanup
        self._y = None
        self._season_index = None
        self._components = None

        if best_aic > best_model_so_far.aic:
            return best_model_so_far
        return best_model

    def _fit_model(self, harmonic_to_check):
        components = self._components.with_harmonic_for_season(
            season_index=self._season_index, new_harmonic=harmonic_to_check
        )
        return self.context.create_case(components=components).fit(self._y)

    def choose_for_season_serial(self, season_index, max_harmonic, best_model_so_far):
        # assertion: best_model_so_far uses harmonics=1 for the seasonality being analysed

        if max_harmonic == 1:  # nothing to search
            return best_model_so_far

        first_harmonics_to_check = 6
        search_direction = -1  # -1 we will be reducing harmonics, 1 we shall be increasing it

        harmonic_to_check = np.min([max_harmonic, first_harmonics_to_check])

        best_model = best_model_so_far
        best_model_aic = np.inf
        if max_harmonic > first_harmonics_to_check:
            level_model = self.fit_model_like_previous_with_harmonic(
                best_model_so_far, season_index, first_harmonics_to_check
            )
            up_model = self.fit_model_like_previous_with_harmonic(
                best_model_so_far, season_index, first_harmonics_to_check + 1
            )
            down_model = self.fit_model_like_previous_with_harmonic(
                best_model_so_far, season_index, first_harmonics_to_check - 1
            )
            # by default we go into less complex models
            search_direction = -1
            harmonic_to_check = first_harmonics_to_check - 1
            best_model = level_model
            best_model_aic = level_model.aic

            if down_model.aic < best_model_aic:
                best_model = down_model
                best_model_aic = down_model.aic
                harmonic_to_check = first_harmonics_to_check - 2

            if up_model.aic < best_model_aic:
                # in such a case we shall go into more complex models
                search_direction = 1
                best_model = up_model
                best_model_aic = up_model.aic
                harmonic_to_check = first_harmonics_to_check + 2

        while harmonic_to_check > 1 and harmonic_to_check <= max_harmonic:
            candidate_model = self.fit_model_like_previous_with_harmonic(
                best_model_so_far, season_index, harmonic_to_check
            )
            if candidate_model.aic > best_model_aic:
                # AIC stopped getting better
                break
            best_model = candidate_model
            best_model_aic = candidate_model.aic
            harmonic_to_check += search_direction

        if best_model_aic < best_model_so_far.aic:
            return best_model

        return best_model_so_far

    def fit_model_like_previous_with_harmonic(self, previous_model, season_index, harmonic_to_check):
        components = previous_model.params.components.with_harmonic_for_season(
            season_index=season_index, new_harmonic=harmonic_to_check
        )
        return self.context.create_case(components=components).fit(previous_model.y)

    @classmethod
    def calculate_max(cls, seasonal_periods, dependency_reduction_function=None):
        if dependency_reduction_function is None:
            # should this be used or _better version?
            dependency_reduction_function = cls.max_harmonic_dependency_reduction
        max_harmonics = [1] * len(seasonal_periods)
        for period_index in range(0, len(seasonal_periods)):
            period_length = seasonal_periods[period_index]

            # for 2,3,4 -> 1; for 5,6 -> 2; for 7,8 -> 3; ...
            max_harmonic = np.max([1, int((period_length - 1) / 2)])
            max_harmonic = dependency_reduction_function(
                max_harmonic_proposal=max_harmonic,
                period_length=period_length,
                seasonal_periods=seasonal_periods
            )
            max_harmonics[period_index] = max_harmonic

        return max_harmonics

    @classmethod
    def max_harmonic_dependency_reduction(cls, max_harmonic_proposal, period_length, seasonal_periods):
        if period_length % 1 != 0:
            # no dependendencies if period length is float
            return max_harmonic_proposal

        shorter_seasonal_periods = seasonal_periods[np.where(seasonal_periods < period_length)]
        max_harmonic = max_harmonic_proposal
        # reduce max harmonic if there is a shorter season
        # that would otherwise repeat the same seasonal trigonometric components
        harmonic = 2
        while harmonic <= max_harmonic:
            if period_length % harmonic == 0:
                amount_of_times_fits_in_period = period_length / harmonic  # this will be integer
                if np.any(shorter_seasonal_periods % amount_of_times_fits_in_period == 0):
                    max_harmonic = harmonic - 1
            harmonic += 1

        return max_harmonic

    @classmethod
    def max_harmonic_dependency_reduction_better(cls, max_harmonic_proposal, period_length, seasonal_periods):
        shorter_seasonal_periods = seasonal_periods[np.where(seasonal_periods < period_length)]
        for shorter_period_length in shorter_seasonal_periods:
            # we need to do type casting here as np.float and np.int64 do not behave well in fractions package
            real_ratio = float(shorter_period_length / period_length)
            # approximate a potentially real number with a rational number
            fraction = fractions.Fraction(real_ratio).limit_denominator(int(period_length) + 1)
            rational_ratio_approximation = fraction.numerator / fraction.denominator

            if not np.isclose(real_ratio, rational_ratio_approximation, atol=1e-5):
                # approximation is bad, no dependency between periods
                continue

            # fraction denominator points to the first harmonic in longer period
            # that shall repeat harmonic in shorter period (being pointed in fraction nominator)
            max_harmonic_proposal = np.min([fraction.denominator - 1, max_harmonic_proposal])

        return max_harmonic_proposal
    
class Case(object):
    """Provides means to choose best model for provided components setup

    Attributes
    ----------
    components: Components
        Components model should use
    model: Model or None
        Best model found.
        None when no fitting occured yet.

    Methods
    """

    def __init__(self, components, context):
        """Creates new BATS/TBATS case

        Don't use this constructor directly. See ContextInterface.create_case

        Parameters
        ----------
        components: Components
            Components the case applies to
        context: ContextInterface
            Used to build models
        """
        self.components = components
        self.context = context
        self.model = None  # not fitted yet

    def fit(self, y):
        """ Fits and chooses best model with chosen components

        Parameters
        ----------
        y: array-like
            Time series to fit the model to and rate the model against

        Returns
        -------
        Model
            Best model by AIC
        """
        best_model = self.fit_initial_model(y)

        if self.components.use_arma_errors:
            # Try adding ARMA to the model
            arma_model = auto_arima(best_model.resid, stationary=True, trend='n',
                                    suppress_warnings=True, error_action='ignore')
            p = arma_model.order[0]
            q = arma_model.order[2]
            if p > 0 or q > 0:  # Found ARMA components
                # Fit model with ARMA errors modelling
                model_candidate = self.fit_case(y, best_model.params.components.with_arma(p, q))
                if model_candidate.aic < best_model.aic:
                    best_model = model_candidate

        self.model = best_model
        return self.model

    def fit_initial_model(self, y):
        # abstract method
        raise NotImplementedError()

    def fit_case(self, y, case_definition):
        """Fits model with provided components to time series

        Parameters
        ----------
        y: array-like
            Time series
        case_definition: Components
            Components for which model should be fit

        Returns
        -------
        Model
            Fitted model
        """
        starting_params = self.context.create_default_starting_params(y, components=case_definition)
        return self.fit_with_starting_params(y, starting_params)

    def fit_with_starting_params(self, y, model_params):
        """ Fits (optimizes) model with provided starting parameters

        Parameters
        ----------
        y: array-like
            Time series
        model_params: ModelParams
            Model parameters

        Returns
        -------
        Model
            optimal model
        """
        optimization = self.context.create_params_optimizer()
        return optimization.optimize(y, model_params).optimal_model()
    
    def fit_initial_model(self, y):
        """Fits model with no ARMA and returns it

        TBATS, unlike BATS, does not check for non-seasonal model,
        non-seasonal models for TBATS are checked when seasonal harmonics are being determined

        Parameters
        ----------
        y: array-like
            Time series

        Returns
        -------
        Model
            Fitted model with no ARMA
        """
        return self.fit_case(y, self.components.without_arma())
    
class ParamsOptimizer(object):
    """ Tries to find optimal seed and parameter values for the model

    Uses linear regression to choose seed values
    and Nelder-Mead optimization to choose model parameters

    Attributes
    ----------
    optimal_params: ModelParams or None
        Optimal model parameters that were found.
        None when no optimization was performed.

    Methods
    -------
    optimize(y, initial_params, calculate_seed=True)
        Seeks for the best seed and parameter values for the model defined by initial params
    converged()
        Returns true when optimization did converge
    optimal_model()
        Returns the best model that was found
    """

    def __init__(self, context):
        self.context = context

        # Initialize optimization params
        self.optimal_params = None  # no parameters found yet
        self._success = False  # did not converge yet
        self._y = None
        self._starting_params = None
        self._scale = None

    def converged(self):
        """Returns true when optimization converged

        Returns
        -------
        bool
            True when converged
        """
        return self._success

    def optimal_model(self):
        """Constructs the best model that was found

        Returns
        -------
        Model
            Optimal model
        """
        if self._y is None:
            self.context.get_exception_handler().exception("No optimization was performed yet", Exception)
        # will return a model even if optimization did not converge
        model = self.context.create_model(self.optimal_params).fit(self._y)
        if not model.is_fitted:
            model.add_warning("Model did not calculate properly and seems unusable.")
        if not model.can_be_admissible():
            model.add_warning("Model is not admissible! Forecasts may be unstable. Check long term forecasts.")
        if not self.converged():
            model.add_warning("Optimization did not converge. Forecasts may be unstable.")
        return model

    def optimize(self, y, initial_params, calculate_seed=True):
        """Finds seed and parameters that minimize likelihood

        Parameters
        ----------
        y: array-like of floats
            Time series
        initial_params: ModelParams
            Model components and initial parameter values
        calculate_seed: bool, optional (default=True)
            If optimizer should also calculate seed x0.
            When False optimization shall use x0 from initial params as seed

        Returns
        -------
        ParamsOptimizer
            Itself
        """
        self._y = y
        self._scale = None  # reset scale

        # Initialize seed using linear regression
        self._starting_params = initial_params
        if calculate_seed:
            x0 = self._calculate_seed_x0(y, initial_params)
            self._starting_params = initial_params.with_x0(x0)

        starting_vector = self._starting_params.to_vector()
        result = minimize(
            self._scale_and_calculate_likelihood,  # function being optimized
            x0=self._inv_scale_vector(starting_vector),
            # self.calculate_likelihood,
            # x0=starting_vector,
            method='Nelder-Mead',
            options={
                'maxiter': 100 * (len(starting_vector) ** 2),
                'fatol': 1e-8,
                # 'disp': True,
            }
        )
        self._success = result.success

        self.optimal_params = self._starting_params.with_vector_values(
            self._scale_vector(result.x)
        )

        return self

    def _scale_and_calculate_likelihood(self, optimization_vector):
        """Scales parameters vector (for performance) and calculates model likelihood"""
        optimization_vector = self._scale_vector(optimization_vector)
        return self._calculate_likelihood(optimization_vector)

    def _calculate_likelihood(self, optimization_vector):
        """Fits model with provided parameters vector to time series and returns its likelihood"""
        infinity = 10 ** 10  # we can not return np.inf as optimization will not work
        # print(optimization_vector)
        params = self._starting_params.with_vector_values(optimization_vector)
        model = self.context.create_model(params, validate_input=False)
        if not model.can_be_admissible():  # don't even calculate the model for such params
            return infinity
        model = model.fit(self._y)
        likelihood = model.likelihood()
        if likelihood == np.inf:
            return infinity
        return likelihood

    def _calculate_seed_x0(self, y, params):
        """Calculates seed values using seed finder (linear regression)"""
        model = self.context.create_model(params.with_zero_x0(), validate_input=False)
        y_tilda = model.fit(y).resid_boxcox

        w = model.matrix.make_w_vector()

        D = model.matrix.calculate_D_matrix()

        w_tilda = np.zeros((len(y), len(w)))
        w_tilda[0, :] = w

        D_transposed = D.T
        for t in range(1, len(y)):
            w_tilda[t, :] = D_transposed @ w_tilda[t - 1, :]

        # TODO I am wondering, since we are removing this ARMA part, do we need to calculate it

        # linear regression to find x0
        seed_finder = self.context.create_seed_finder(params.components)
        return seed_finder.find(w_tilda, y_tilda)

    def _scale_vector(self, vector):
        """Scales vector"""
        scale = self._get_scale()
        return vector * scale

    def _inv_scale_vector(self, vector):
        """Scales vector back"""
        scale = self._get_scale()
        return vector / scale

    def _get_scale(self):
        """Provides vector value scaling factors used to speed-up optimization"""
        if self._scale is not None:
            return self._scale
        components = self._starting_params.components
        scale = [[0.01]]  # alpha scale
        if components.use_box_cox:
            scale.append([0.001])  # box-cox lambda scale
        if components.use_trend:
            scale.append([0.01])  # beta scale
            if components.use_damped_trend:
                scale.append([0.01])  # phi scale
        if components.gamma_params_amount() > 0:
            scale.append([1e-5] * components.gamma_params_amount())  # seasonal parameters scale
        if components.arma_length():
            scale.append([0.1] * components.arma_length())  # ARMA parameters scale
        self._scale = np.concatenate(scale)
        return self._scale
        
class MatrixBuilder(object):
    def __init__(self, model_params):
        self.params = model_params

    def calculate_D_matrix(self):
        F = self.make_F_matrix()
        g = self.make_g_vector()
        w = self.make_w_vector()
        D = F - np.outer(g, w)
        return D

    def make_seasonal_components_for_w(self):
        raise NotImplementedError()

    def make_gamma_vector(self):
        raise NotImplementedError()

    def make_A_matrix(self):
        raise NotImplementedError()

    def seasonal_components_amount(self):
        return self.params.seasonal_components_amount()

    def make_w_vector(self):
        ar_coefs = self.params.ar_coefs
        ma_coefs = self.params.ma_coefs

        w = np.concatenate([
            [1.0],
            [self.params.phi],
            self.make_seasonal_components_for_w(),
            ar_coefs,
            ma_coefs
        ])
        w = w[w != np.array(None)]
        return np.asarray(w, dtype=float)

    def make_g_vector(self):
        g = np.concatenate([
            [self.params.alpha],
            [self.params.beta],
            self.make_gamma_vector(),
            ArrayHelper.make_one_and_zeroes_vector(self.params.components.p),
            ArrayHelper.make_one_and_zeroes_vector(self.params.components.q),
        ])
        g = g[g != np.array(None)]
        return np.asarray(g, dtype=float)

    def make_F_matrix(self):
        ar_coefs = self.params.ar_coefs
        ma_coefs = self.params.ma_coefs
        phi = ArrayHelper.to_array(self.params.phi)
        seasonal_periods = self.params.components.seasonal_periods

        tao = self.seasonal_components_amount()
        p = len(ar_coefs)
        q = len(ma_coefs)

        has_beta = self.params.components.use_trend
        has_phi = self.params.components.use_trend  # Even if use_damped_trend=False phi is used and fixed to 1.0
        has_seasonal = (tao > 0)

        F = []

        row = [np.ones((1, 1))]
        if has_phi:
            row.append(phi)
        if has_seasonal:
            row.append(np.zeros((1, tao)))
        if p > 0:
            row.append(self.params.alpha * ar_coefs)
        if q > 0:
            row.append(self.params.alpha * ma_coefs)
        F.append(row)

        if has_beta:
            row = [np.zeros((1, 1))]
            if has_phi:
                row.append(phi)
            if has_seasonal:
                row.append(np.zeros((1, tao)))
            if p > 0:
                row.append(self.params.beta * ar_coefs)
            if q > 0:
                row.append(self.params.beta * ma_coefs)
            F.append(row)

        if has_seasonal:
            row = [np.zeros((tao, 1))]
            if has_phi:
                row.append(np.zeros((tao, 1)))
            row.append(self.make_A_matrix())  # A matrix
            gamma_vectors = self.make_gamma_vector()
            if p > 0:
                row.append(np.outer(gamma_vectors, ar_coefs))  # B matrix
            if q > 0:
                row.append(np.outer(gamma_vectors, ma_coefs))  # C matrix
            F.append(row)

        if p > 0:
            row = [np.zeros((p, 1))]
            if has_phi:
                row.append(np.zeros((p, 1)))
            if has_seasonal:
                row.append(np.zeros((p, tao)))
            ar_matrix = np.block([[ar_coefs], [np.eye(p - 1 if p > 0 else 0, p)]])
            row.append(ar_matrix)
            if q > 0:
                ar_matrix_ma_part = np.block([[ma_coefs], [np.zeros((p - 1 if p > 0 else 0, q))]])
                row.append(ar_matrix_ma_part)
            F.append(row)

        if q > 0:
            row = [np.zeros((q, 1))]
            if has_phi:
                row.append(np.zeros((q, 1)))
            if has_seasonal:
                row.append(np.zeros((q, tao)))
            if p > 0:
                ma_matrix_ar_part = np.zeros((q, p))
                row.append(ma_matrix_ar_part)
            ma_matrix = np.eye(q, q, -1)
            row.append(ma_matrix)
            F.append(row)

        return np.block(F)

    def make_seasonal_components_for_w(self):
        seasonal_components = []
        for harmonic in self.params.components.seasonal_harmonics:
            if harmonic > 0:
                seasonal_components.append([1.0] * harmonic)
                seasonal_components.append([0.0] * harmonic)
        if len(seasonal_components) > 0:
            seasonal_components = np.concatenate(seasonal_components)
        return seasonal_components

    def make_gamma_vector(self):
        gamma_1 = self.params.gamma_1()
        gamma_2 = self.params.gamma_2()
        seasonal_harmonics = self.params.components.seasonal_harmonics
        gamma_vectors = []
        for i in range(0, len(seasonal_harmonics)):  # assertion: seasonal_harmonics length equals amount of periods
            k = seasonal_harmonics[i]
            gamma_vectors.append([gamma_1[i]] * k)
            gamma_vectors.append([gamma_2[i]] * k)
        if len(gamma_vectors) > 0:
            gamma_vectors = np.concatenate(gamma_vectors)
        return np.asarray(gamma_vectors)

    def make_A_matrix(self):
        seasonal_periods = self.params.components.seasonal_periods
        seasonal_harmonics = self.params.components.seasonal_harmonics
        if len(seasonal_periods) == 0:
            return np.zeros((0, 0))
        A_array = []
        for period in range(0, len(seasonal_periods)):
            harmonics_amount = seasonal_harmonics[period]
            if harmonics_amount == 0:
                continue
            period_length = seasonal_periods[period]
            period_lambda = 2 * np.pi * np.asarray(range(1, harmonics_amount + 1)) / period_length
            cos_coefs = np.diag(np.cos(period_lambda))
            sin_coefs = np.diag(np.sin(period_lambda))
            Ai = np.block([
                [cos_coefs, sin_coefs],
                [-sin_coefs, cos_coefs],
            ])
            A_array.append(Ai)
        tao = int(2 * np.sum(seasonal_harmonics))
        dsum = np.zeros((tao, tao))
        offsetRow = 0
        offsetCol = 0
        for Ai in A_array:
            dsum[offsetRow:offsetRow + Ai.shape[0], offsetCol:offsetCol + Ai.shape[1]] = Ai
            offsetRow += Ai.shape[0]
            offsetCol += Ai.shape[1]
        return dsum
    
class SeedFinder(object):

    def __init__(self, components):
        """
        :param Components components:
        :return:
        """
        self.components = components
        self.mask = None

    def to_matrix_for_linear_regression(self, w_tilda):
        # abstract method
        raise NotImplementedError()

    def from_linear_regression_coefs_to_x0(self, linear_regression_coefs):
        # abstract method
        raise NotImplementedError()

    def find(self, w_tilda, residuals):
        w_for_lr = self.to_matrix_for_linear_regression(w_tilda)

        # this makes sure that coefficient for all zeroes dimension will be zero
        # without this calculated coefficient may be very large and unrealistic
        for i in range(w_for_lr.shape[1]):
            if np.allclose(w_for_lr[:, i], 0):
                w_for_lr[:, i] = [0] * len(w_for_lr)

        linear_regression = LinearRegression(fit_intercept=False)
        coefs = np.asarray(linear_regression.fit(w_for_lr, residuals).coef_)
        return self.from_linear_regression_coefs_to_x0(coefs)

    def to_matrix_for_linear_regression(self, w_tilda):
        w_tilda_obj = ComponentMatrix(w_tilda, self.components).without_arma()
        return w_tilda_obj.as_matrix()

    def from_linear_regression_coefs_to_x0(self, linear_regression_coefs):
        lr_coefs = ComponentMatrix(
            linear_regression_coefs,
            model_components=self.components,
            append_arma_coefs=True  # ARMA is not part of linear_regression so we need to re-add it
        )
        return lr_coefs.as_vector()
    
class Components(object):
    """Contains all the information necessary to determine the amount and the structure of parameters

    Parameters
    ----------
    use_box_cox: bool
        If box cox will be used
    box_cox_bounds: tuple, shape=(2,)
        Minimal and maximal allowed values for Box-Cox lambda transformation.
    use_trend: bool
        If trend will be used
    use_damped_trend: bool
        If trend damping will apply. Applicable only when use_trend=True
    seasonal_periods: array-like
        Seasonal period lengths (amount of observations for one period of each seasonality)
    use_arma_errors:
        If ARMA(p,q) residuals modelling shall be tried.
    p: int
        Amount of AR(p) terms for ARMA(p,q) residuals modelling.
        If use_arma_errors=False then p=0
    q: int
        Amount of MA(p) terms for ARMA(p,q) residuals modelling.
        If use_arma_errors=False then q=0
    """

    def __init__(self, use_box_cox=False, use_trend=False, use_damped_trend=False,
                 seasonal_periods=None, seasonal_harmonics=None, use_arma_errors=False, p=0, q=0,
                 box_cox_bounds=(0, 1)):
        """Contains all the information necessary to determine the amount and the structure of parameters

        Does not contain model parameter values

        Parameters
        ----------
        use_box_cox: bool, optional (default=False)
            If box cox will be used
        use_trend: bool, optional (default=False)
            If trend will be used
        use_damped_trend: bool, optional (default=False)
            If trend damping will apply. Applicable only when use_trend=True
        seasonal_periods: array-like or None, optional (default=None)
            Seasonal period lengths (amount of observations for one period of each seasonality)
            When None, there there will be no seasonal periods
        use_arma_errors: bool, optional (default=False)
            If ARMA(p,q) residuals modelling shall be tried.
        p: int, optional (default=0)
            Amount of AR(p) terms for ARMA(p,q) residuals modelling.
            If use_arma_errors=False then p=0
        q: int, optional (default=0)
            Amount of MA(p) terms for ARMA(p,q) residuals modelling.
            If use_arma_errors=False then q=0
        box_cox_bounds: tuple, shape=(2,), optional (default=(0, 1))
            Minimal and maximal allowed values for Box-Cox lambda transformation.
        """
        self.use_box_cox = use_box_cox
        self.box_cox_bounds = box_cox_bounds
        self.use_trend = use_trend
        self.use_damped_trend = False
        if self.use_trend:  # only when trend is used
            self.use_damped_trend = use_damped_trend
        self.seasonal_periods = self._normalize_seasons(seasonal_periods)
        self.__use_arma(do_use=use_arma_errors, p=p, q=q)
        self._init_seasonal_harmonics(seasonal_harmonics)

    @classmethod
    def create_constant_components(cls):
        # abstract method
        raise NotImplementedError()

    def _normalize_seasons(self, seasonal_periods):
        # abstract method
        raise NotImplementedError()

    def seasonal_components_amount(self):
        # abstract method
        raise NotImplementedError()

    def gamma_params_amount(self):
        # abstract method
        raise NotImplementedError()

    def _seasonal_summary(self):
        # abstract method
        raise NotImplementedError()

    def arma_length(self):
        """Returns amount of ARMA(p,q) parameters"""
        return self.p + self.q

    def summary(self):
        """Returns components summary

        Returns
        -------
        str
            summary of components
        """
        s = "Use Box-Cox: %r\n" % self.use_box_cox
        s += "Use trend: %r\n" % self.use_trend
        s += "Use damped trend: %r\n" % self.use_damped_trend
        s += "Seasonal periods: %s\n" % self.seasonal_periods
        s += self._seasonal_summary()
        s += "ARMA errors (p, q): (%d, %d)\n" % (self.p, self.q)
        return s

    def with_seasonal_periods(self, seasonal_periods):
        """Creates copy of itself but with new seasonal periods

        Parameters
        ----------
        seasonal_periods: array-like
            New season lengths

        Returns
        -------
        Components
            copy of components with new seasonal periods
        """
        components = copy.deepcopy(self)
        components.seasonal_periods = self._normalize_seasons(seasonal_periods)
        return components

    def without_seasonal_periods(self):
        """Creates copy itself without seasonality

        Returns
        -------
        Components
            copy of components without seasonal periods
        """
        components = copy.deepcopy(self)
        components.seasonal_periods = np.asarray([])
        return components

    def without_arma(self):
        """Creates copy itself without ARMA components

        Returns
        -------
        Components
            copy of components without ARMA
        """
        components = copy.deepcopy(self)
        return components.__use_arma(False)

    def with_arma(self, p=0, q=0):
        """Creates copy itself with provided ARMA components

        Returns
        -------
        Components
            copy of components with provided ARMA(p,q) degrees
        """
        components = copy.deepcopy(self)
        return components.__use_arma(do_use=True, p=p, q=q)

    def is_box_cox_in_bounds(self, box_cox_lambda):
        """Tells if provided Box-Cox lambda is within allowed interval

        When box cox is not used, returns True regardless of lambda value.

        Returns
        -------
        bool
            True when lambda is in bounds
        """
        if self.use_box_cox:
            return self.box_cox_bounds[0] <= box_cox_lambda <= self.box_cox_bounds[1]
        return True

    def __use_arma(self, do_use=True, p=0, q=0):
        """Modifies object state so that ARMA parameters according to provided"""
        self.use_arma_errors = do_use
        self.p = 0
        self.q = 0
        if do_use:  # only when ARMA errors are used
            self.p = p
            self.q = q
        return self

    @classmethod
    def create_constant_components(cls):
        return cls(use_box_cox=False, use_trend=False, seasonal_periods=None, use_arma_errors=False)

    def gamma_params_amount(self):
        """TBATS model contains two gamma parameters for each seasonality"""
        return 2 * len(self.seasonal_periods)

    def seasonal_components_amount(self):
        """TBATS model contains two seed values for each seasonality being modelled"""
        return self.seasonal_harmonics * 2

    def with_harmonics_as_ones(self):
        """Creates copy of itself but with all harmonics set to 1

        Returns
        -------
        Components
            copy of components with all harmonics set to 1
        """
        me = copy.deepcopy(self)
        me._init_seasonal_harmonics()  # sets them to a vector of ones
        return me

    def with_harmonic_for_season(self, season_index, new_harmonic):
        """Creates copy of itself with provided harmonics amount for chosen season.

        Parameters
        ----------
        season_index: int
            Index of the season to change harmonic for.
            Index for first season is 0.
        new_harmonic: int
            New amount of harmonics for this season.
            Only positive values are allowed.

        Returns
        -------
        Components
            copy of components with provided harmonics amount for chosen season.
        """
        me = copy.deepcopy(self)
        me.seasonal_harmonics[season_index] = new_harmonic
        return me

    def with_seasonal_periods(self, seasonal_periods):
        """Creates copy of itself but with new seasonal periods

        All harmonics will be set to 1

        Parameters
        ----------
        seasonal_periods: array-like
            New season lengths

        Returns
        -------
        Components
            copy of components with new seasonal periods
        """
        me = super().with_seasonal_periods(seasonal_periods)
        me._init_seasonal_harmonics()
        return me

    def without_seasonal_periods(self):
        """Creates copy itself without seasonality

        Returns
        -------
        Components
            copy of components without seasonal periods
        """
        me = super().without_seasonal_periods()
        me._init_seasonal_harmonics()
        return me

    def _normalize_seasons(self, seasonal_periods):
        """Ensures all seasons are float values"""
        return ArrayHelper.to_array(seasonal_periods, float)

    def _init_seasonal_harmonics(self, seasonal_harmonics=None):
        self.seasonal_harmonics = ArrayHelper.to_array(seasonal_harmonics, int)
        if len(self.seasonal_harmonics) != len(self.seasonal_periods):
            self.seasonal_harmonics = np.asarray([1] * len(self.seasonal_periods), int)

    def _seasonal_summary(self):
        return "Seasonal harmonics %s\n" % self.seasonal_harmonics
    
class ModelParams(object):
    """Holds all parameters needed to calculate model and forecasts

    Attributes
    ----------
    components: Components
        Defines which components are used in the model (trend, box-cox, seasonalities, ...)
    alpha: float
        Smoothing parameter value
    beta: float or None
        Trend smoothing parameter value.
        None when trend is not used.
        Also see components.use_trend.
    phi: float or None
        Trend damping parameter value.
        None when trend is not used. 1.0 when trend is used but damping is not.
        Also see components.use_damped_trend.
    box_cox_lambda: float or None
        Box-Cox transformation lambda parameter value
        None when series is not being transformed.
        Also see components.use_box_cox.
    gamma_params: array-like of floats
        Seasonal smoothing parameters.
        Empty array when there is no seasonality in the model.
        Also see components.seasonal_periods
    ar_coefs: array-like of floats
        AR(p) parameters used for residuals modeling.
        Empty array when there is no ARMA residuals modelling.
        Also see components.p and components.use_arma_errors.
    ma_coefs: array-like of floats or None
        MA(q) parameters used for residuals modeling.
        Empty array when there is no ARMA residuals modelling.
        Also see components.q and components.use_arma_errors.
    x0: array-like of floats or None
        Seed state for computations consisting of trend, seasonal and ARMA related seeds.
    """

    def __init__(self, components, alpha, beta=None, phi=None, box_cox_lambda=None,
                 gamma_params=None,
                 ar_coefs=None, ma_coefs=None, x0=None):
        """Holds all parameters needed to calculate model and forecasts

        Parameters
        ----------
        components: Components
            Defines which components are used in the model (trend, box-cox, seasonalities, ...)
        alpha: float
            Smoothing parameter value
        beta: float or None
            Trend smoothing parameter value.
            None when trend is not used.
            Also see components.use_trend.
        phi: float or None
            Trend damping parameter value.
            None when damping is not used.
            Also see components.use_damped_trend.
        box_cox_lambda: float or None
            Box-Cox transformation lambda parameter value
            None when series is not being transformed.
            Also see components.use_box_cox.
        gamma_params: array-like of floats or None
            Seasonal smoothing parameters.
            Also see components.seasonal_periods
        ar_coefs: array-like of floats or None
            AR(p) parameters used for residuals modeling.
            Also see components.p and components.use_arma_errors.
        ma_coefs: array-like of floats or None
            MA(q) parameters used for residuals modeling.
            Also see components.q and components.use_arma_errors.
        x0: array-like of floats or None
            Seed state for computations consisting of trend, seasonal and ARMA related seeds.
            When not provided will be initialized to a vector of zeroes.
        """
        self.components = components
        self.alpha = alpha
        self.box_cox_lambda = None
        if self.components.use_box_cox:
            self.box_cox_lambda = box_cox_lambda
        self.beta = None
        self.phi = None
        if self.components.use_trend:
            self.beta = beta
            self.phi = 1.
            if self.components.use_damped_trend:
                self.phi = phi
        self.gamma_params = self._normalize_gamma_params(gamma_params)

        self.__init_arma(ar_coefs, ma_coefs)

        self.__init_x0(x0)

    @classmethod
    def with_default_starting_params(cls, y, components):
        # abstract method
        raise NotImplementedError()

    def seasonal_components_amount(self):
        # abstract method
        raise NotImplementedError()

    def _normalize_gamma_params(self, gamma_params=None):
        # abstract method
        raise NotImplementedError()

    @classmethod
    def find_initial_box_cox_lambda(cls, y, components):
        """ Chooses starting Box-Cox lambda parameter using Guerrero method.

        Parameters
        ----------
        y: array-like
            Time series
        components: Components
            Components of the model

        Returns
        -------
        float or None
            Lambda parameter or None when no Box-Cox transformation applies.
        """
        if not components.use_box_cox:
            return None
        return find_box_cox_lambda(
            y,
            seasonal_periods=components.seasonal_periods,
            bounds=components.box_cox_bounds,
        )

    def with_arma(self, p=0, q=0):
        """Returns copy of itself with provided ARMA levels.

        ARMA coefficients are initialized to vectors of lengths p and q of zero values.

        Parameters
        ----------
        p: int
            Auto-regressive level p
        q: int
            Moving average level q

        Returns
        -------
        ModelParams
            Copy with ARMA of provided levels
        """
        me = copy.deepcopy(self)
        me.components = self.components.with_arma(p, q)
        me.__init_arma()
        return me

    def with_zero_x0(self):
        """Returns a copy of itself with seed state values set to zeroes.

        Returns
        -------
        ModelParams
            Copy with x0 as a vector of zeroes
        """
        me = copy.deepcopy(self)
        me.__init_x0()
        return me

    def with_x0(self, x0):
        """Returns a copy of itself with seed states set to provided values.

        Parameters
        ----------
        x0: array-like of floats
            Seed states

        Returns
        -------
        ModelParams
            Copy with x0 set to provided values
        """
        me = copy.deepcopy(self)
        me.__init_x0(x0)
        return me

    def with_vector_values(self, vector):
        """Returns a copy of itself with model parameters taken from the vector

        If necessary x0 is re-transformed to match new Box-Cox lambda parameter.

        Parameters
        ----------
        vector: array-like of floats
            A vector with model parameters. When all parameters are used it consist of:
            (alpha, box_cox_lambda, beta, phi, gamma parameters, AR coefficients, MA coefficients)
            When some components are not used they are also not present in the vector.

        Returns
        -------
        ModelParams
            A copy of itself with model parameters taken from the vector
        """
        x0 = self.x0.copy()

        alpha = vector[0]

        offset = 1
        boxcox = None
        if self.components.use_box_cox:
            boxcox = vector[offset]
            # recalculate x0 according to changed box-cox parameter
            x0 = boxcox(
                inv_boxcox(x0, self.box_cox_lambda),
                boxcox
            )

            offset += 1

        beta = None
        if self.components.use_trend:
            beta = vector[offset]
            offset += 1

        phi = None
        if self.components.use_damped_trend:  # note that damped trend is used only when trend is used
            phi = vector[offset]
            offset += 1

        gamma_params = vector[offset:(offset + self.components.gamma_params_amount())]  # may be empty
        offset += len(self.components.seasonal_periods)

        ar_coefs = vector[offset:(offset + self.components.p)]  # may be empty
        offset += self.components.p

        ma_coefs = vector[offset:(offset + self.components.q)]  # may be empty
        # offset += self.components.q

        return self.__class__(components=self.components,
                              alpha=alpha, beta=beta, phi=phi, box_cox_lambda=boxcox,
                              gamma_params=gamma_params,
                              ar_coefs=ar_coefs, ma_coefs=ma_coefs, x0=x0)

    def _create_x0_of_zeroes(self):
        """Creates seed vector of proper length of zeroes"""
        x0_length = 1
        if self.components.use_trend:
            x0_length += 1

        x0_length += self.seasonal_components_amount()

        x0_length += self.components.arma_length()

        return np.asarray([0] * x0_length)

    def to_vector(self):
        v = [[self.alpha]]
        if self.components.use_box_cox:
            v.append([self.box_cox_lambda])
        if self.components.use_trend:
            v.append([self.beta])
        if self.components.use_damped_trend:
            v.append([self.phi])
        if self.components.gamma_params_amount() > 0:
            v.append(self.gamma_params)
        if self.components.p > 0:
            v.append(self.ar_coefs)
        if self.components.q > 0:
            v.append(self.ma_coefs)
        return np.concatenate(v)

    def amount(self):
        """
        Amount of parameters in the model, including seed state
        :return: int
        """
        amount = 1
        if self.components.use_trend:
            amount += 1
        if self.components.use_damped_trend:
            amount += 1
        if self.components.use_box_cox:
            amount += 1

        return len(self.x0) + amount + self.components.gamma_params_amount() + self.components.arma_length()

    def is_box_cox_in_bounds(self):
        return self.components.is_box_cox_in_bounds(self.box_cox_lambda)

    def summary(self):
        s = self.components.summary()
        if not self.box_cox_lambda is None:
            s += 'Box-Cox Lambda %f\n' % self.box_cox_lambda
        s += 'Smoothing (Alpha): %f\n' % self.alpha
        if not self.beta is None:
            s += 'Trend (Beta): %f\n' % self.beta
        if not self.phi is None:
            s += 'Damping Parameter (Phi): %f\n' % self.phi
        s += 'Seasonal Parameters (Gamma): %s\n' % self.gamma_params
        s += 'AR coefficients %s\n' % self.ar_coefs
        s += 'MA coefficients %s\n' % self.ma_coefs
        s += 'Seed vector %s\n' % self.x0
        return s

    def __init_arma(self, ar_coefs=None, ma_coefs=None):
        self.ar_coefs = ArrayHelper.to_array(ar_coefs)
        self.ma_coefs = ArrayHelper.to_array(ma_coefs)

        if self.components.p > 0 and len(self.ar_coefs) == 0:
            self.ar_coefs = np.asarray([0] * self.components.p)

        if self.components.q > 0 and len(self.ma_coefs) == 0:
            self.ma_coefs = np.asarray([0] * self.components.q)

    def __init_x0(self, x0=None):
        self.x0 = x0
        if self.x0 is None:
            self.x0 = self._create_x0_of_zeroes()

    @classmethod
    def with_default_starting_params(cls, y, components):
        """Factory method for starting model parameters.

        Parameters
        ----------
        y: array-like of floats
            Time series
        components: Components
            Components used in the model

        Returns
        -------
        ModelParams
            Default starting params.
        """
        alpha = 0.09

        beta = None
        phi = None
        if components.use_trend:
            beta = 0.05
            phi = 1
            if components.use_damped_trend:
                phi = 0.999

        # Here TBATS differs from BATS as staring gamma parameters are zeroes for TBATS
        gamma_params = None
        if len(components.seasonal_periods) > 0:
            gamma_params = [0.0] * components.gamma_params_amount()

        box_cox_lambda = cls.find_initial_box_cox_lambda(y, components)

        # note that ARMA and x0 will be initialized to 0's in constructor
        return cls(components=components,
                   alpha=alpha, beta=beta, phi=phi,
                   gamma_params=gamma_params,
                   box_cox_lambda=box_cox_lambda)

    def seasonal_components_amount(self):
        """TBATS requires this many seed state values for seasonalities"""
        return int(2 * self.components.seasonal_harmonics.sum())

    def gamma_1(self):
        """Gamma 1 smoothing parameters are kept in even position of gamma vector"""
        return self.gamma_params[range(0, len(self.gamma_params), 2)]

    def gamma_2(self):
        """Gamma 2 smoothing parameters are kept in odd position of gamma vector"""
        return self.gamma_params[range(1, len(self.gamma_params), 2)]

    def _normalize_gamma_params(self, gamma_params=None):
        """Ensures gamma_params is an array. If necessary it is initialized to zeroes."""
        gamma_params = ArrayHelper.to_array(gamma_params, float)
        expected_params_amount = 2 * len(self.components.seasonal_periods)
        if len(gamma_params) != expected_params_amount:
            gamma_params = np.asarray([0.0] * expected_params_amount, float)
        return gamma_params
    
class Context(object):
    def __init__(self, show_warnings=True, n_jobs=None, multiprocessing_start_method=None):
        self.exception_handler = ExceptionHandler(show_warnings)
        self.n_jobs = n_jobs
        self.multiprocessing_start_method = multiprocessing_start_method

    def get_exception_handler(self):
        return self.exception_handler

    def multiprocessing(self):
        if self.n_jobs == 1:
            return dummy_processing
        if self.multiprocessing_start_method is None:
            return actual_processing
        return actual_processing.get_context(self.multiprocessing_start_method)
    
    def create_constant_model(self, constant_value):
        return self.create_model(
            ModelParams(components=Components.create_constant_components(), alpha=0, x0=[constant_value])
        )

    def create_model(self, params, validate_input=True):
        return Model(
            params,
            validate_input=validate_input,
            context=self,
        )

    def create_seed_finder(self, components):
        return SeedFinder(components)

    def create_matrix_builder(self, params):
        base_builder = MatrixBuilder(params)
        return MatrixBuilderCache(base_builder)

    def create_default_starting_params(self, y, components):
        return ModelParams.with_default_starting_params(y, components=components)

    def create_params_optimizer(self):
        return ParamsOptimizer(self)

    def create_components(self, **components):
        return Components(**components)

    def create_case_from_dictionary(self, **components_dictionary):
        return self.create_case(components=self.create_components(**components_dictionary))

    def create_case(self, components):
        return Case(components=components, context=self)

    def create_harmonics_choosing_strategy(self):
        return HarmonicsChoosingStrategy(self, checking_range=self.n_jobs)
    
class TBATS(BaseEstimator):
    """
    TBATS estimator used to fit and select best performing model.

    TBATS (Exponential smoothing state space model with Box-Cox
    transformation, ARMA errors, Trigonometric Trend and Seasonal components.)

    Model has been described in De Livera, Hyndman & Snyder (2011).

    All of the useful methods have been implemented in parent Estimator class.
    """

    def __init__(self,
                 use_box_cox=None, box_cox_bounds=(0, 1),
                 use_trend=None, use_damped_trend=None,
                 seasonal_periods=None, use_arma_errors=True,
                 show_warnings=True,
                 n_jobs=None, multiprocessing_start_method='spawn',
                 context=None):
        """ Class constructor

        Parameters
        ----------
        use_box_cox: bool or None, optional (default=None)
            If Box-Cox transformation of original series should be applied.
            When None both cases shall be considered and better is selected by AIC.
        box_cox_bounds: tuple, shape=(2,), optional (default=(0, 1))
            Minimal and maximal Box-Cox parameter values.
        use_trend: bool or None, optional (default=None)
            Indicates whether to include a trend or not.
            When None both cases shall be considered and better is selected by AIC.
        use_damped_trend: bool or None, optional (default=None)
            Indicates whether to include a damping parameter in the trend or not.
            Applies only when trend is used.
            When None both cases shall be considered and better is selected by AIC.
        seasonal_periods: iterable or array-like of floats, optional (default=None)
            Length of each of the periods (amount of observations in each period).
            TBATS accepts int and float values here.
            When None or empty array, non-seasonal model shall be fitted.
        use_arma_errors: bool, optional (default=True)
            When True BATS will try to improve the model by modelling residuals with ARMA.
            Best model will be selected by AIC.
            If False, ARMA residuals modeling will not be considered.
        show_warnings: bool, optional (default=True)
            If warnings should be shown or not.
            Also see Model.warnings variable that contains all model related warnings.
        n_jobs: int, optional (default=None)
            How many jobs to run in parallel when fitting BATS model.
            When not provided BATS shall try to utilize all available cpu cores.
        multiprocessing_start_method: str, optional (default='spawn')
            How threads should be started.
            See https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods
        context: abstract.ContextInterface, optional (default=None)
            For advanced users only. Provide this to override default behaviors
        """
        if context is None:
            # the default TBATS context
            context = Context(show_warnings, n_jobs=n_jobs, multiprocessing_start_method=multiprocessing_start_method)
        self.initializeModel(context, use_box_cox=use_box_cox, box_cox_bounds=box_cox_bounds,
                         use_trend=use_trend, use_damped_trend=use_damped_trend,
                         seasonal_periods=seasonal_periods, use_arma_errors=use_arma_errors,
                         n_jobs=n_jobs)
    """Base estimator for BATS and TBATS models

    Methods
    -------
    fit(y)
        Fit to y and select best performing model based on AIC criterion.
    """

    def initializeModel(self, context,
                 use_box_cox=None, box_cox_bounds=(0, 1),
                 use_trend=None, use_damped_trend=None,
                 seasonal_periods=None, use_arma_errors=True,
                 n_jobs=None):
        """ Class constructor

        Parameters
        ----------
        context: abstract.ContextInterface
            For advanced users only. Provide this to override default behaviors
        use_box_cox: bool or None, optional (default=None)
            If Box-Cox transformation of original series should be applied.
            When None both cases shall be considered and better is selected by AIC.
        box_cox_bounds: tuple, shape=(2,), optional (default=(0, 1))
            Minimal and maximal Box-Cox parameter values.
        use_trend: bool or None, optional (default=None)
            Indicates whether to include a trend or not.
            When None both cases shall be considered and better is selected by AIC.
        use_damped_trend: bool or None, optional (default=None)
            Indicates whether to include a damping parameter in the trend or not.
            Applies only when trend is used.
            When None both cases shall be considered and better is selected by AIC.
        seasonal_periods: iterable or array-like, optional (default=None)
            Length of each of the periods (amount of observations in each period).
            BATS accepts only int values here.
            When None or empty array, non-seasonal model shall be fitted.
        use_arma_errors: bool, optional (default=True)
            When True BATS will try to improve the model by modelling residuals with ARMA.
            Best model will be selected by AIC.
            If False, ARMA residuals modeling will not be considered.
        show_warnings: bool, optional (default=True)
            If warnings should be shown or not.
            Also see Model.warnings variable that contains all model related warnings.
        n_jobs: int, optional (default=None)
            How many jobs to run in parallel when fitting BATS model.
            When not provided BATS shall try to utilize all available cpu cores.
        """
        self.context = context
        self.n_jobs = n_jobs

        self.seasonal_periods = self._normalize_seasonal_periods(seasonal_periods)
        self.use_box_cox = use_box_cox
        self.box_cox_bounds = box_cox_bounds
        self.use_arma_errors = use_arma_errors
        self.use_trend = use_trend
        if use_trend is False:
            if use_damped_trend is True:
                self.context.get_exception_handler().warn(
                    "When use_damped_trend can be used only with use_trend. Setting damped trend to False.",
                    Warning
                )
            use_damped_trend = False
        self.use_damped_trend = use_damped_trend

    def _normalize_seasonal_periods(self, seasonal_periods):
        # abstract method
        raise NotImplementedError()

    def _do_fit(self, y):
        # abstract method
        raise NotImplementedError()

    def fit(self, y):
        """Fit model to observations ``y``.

        :param y: array-like or iterable, shape=(n_samples,)
        :return: abstract.Model, Fitted model
        """
        y = self._validate(y)
        if y is False:
            # Input data is not valid and no exception was raised yet.
            # This can happen only when one overrides default exception handler (see tbats.error.ExceptionHandler)
            return None

        if np.allclose(y, y[0]):
            return self.context.create_constant_model(y[0]).fit(y)

        best_model = self._do_fit(y)

        for warning in best_model.warnings:
            self.context.get_exception_handler().warn(warning, Warning)

        return best_model

    def _validate(self, y):
        """Validates input time series. Also adjusts box_cox if necessary."""
        try:
            y = c1d(check_array(y, ensure_2d=False, force_all_finite=True, ensure_min_samples=1,
                                copy=True, dtype=np.float64))  # type: np.ndarray
        except Exception as validation_exception:
            self.context.get_exception_handler().exception(
                "y series is invalid", Exception, previous_exception=validation_exception
            )
            return False

        if np.any(y <= 0):
            if self.use_box_cox is True:
                self.context.get_exception_handler().warn(
                    "Box-Cox transformation (use_box_cox) was forced to True "
                    "but there are negative values in input series. "
                    "Setting use_box_cox to False.",
                    Warning
                )
            self.use_box_cox = False

        return y

    def _case_fit(self, components_combination):
        """Internal method used by parallel computation."""
        case = self.context.create_case_from_dictionary(**components_combination)
        return case.fit(self._y)

    def _choose_model_from_possible_component_settings(self, y, components_grid):
        """Fits all models in a grid and returns best one by AIC

        Returns
        -------
            abstract.Model
                Best model by AIC
        """
        self._y = y
        # note n_jobs = None means to use cpu_count()
        with self.context.multiprocessing().Pool(processes=self.n_jobs) as pool:
            models = pool.map(self._case_fit, components_grid)
            pool.close()
        self._y = None  # clean-up
        if len(models) == 0:
            return None
        best_model = models[0]
        for model in models:
            if model.aic < best_model.aic:
                best_model = model
        return best_model

    def _prepare_components_grid(self, seasonal_harmonics=None):
        """Provides a grid of all allowed model component combinations.

        Parameters
        ----------
        seasonal_harmonics: array-like or None
            When provided all component combinations shall contain those harmonics
        """
        allowed_combinations = []

        use_box_cox = self.use_box_cox

        base_combination = {
            'use_box_cox': self.__prepare_component_boolean_combinations(use_box_cox),
            'box_cox_bounds': [self.box_cox_bounds],
            'use_arma_errors': [self.use_arma_errors],
            'seasonal_periods': [self.seasonal_periods],
        }
        if seasonal_harmonics is not None:
            base_combination['seasonal_harmonics'] = [seasonal_harmonics]

        if self.use_trend is not True:  # False or None
            allowed_combinations.append({
                **base_combination,
                **{
                    'use_trend': [False],
                    'use_damped_trend': [False],  # Damped trend must be False when trend is False
                }
            })

        if self.use_trend is not False:  # True or None
            allowed_combinations.append({
                **base_combination,
                **{
                    'use_trend': [True],
                    'use_damped_trend': self.__prepare_component_boolean_combinations(self.use_damped_trend),
                }
            })
        return ParameterGrid(allowed_combinations)

    def _prepare_non_seasonal_components_grid(self):
        """Provides a grid of all allowed  non-season model component combinations."""
        allowed_combinations = []

        use_box_cox = self.use_box_cox

        base_combination = {
            'use_box_cox': self.__prepare_component_boolean_combinations(use_box_cox),
            'box_cox_bounds': [self.box_cox_bounds],
            'use_arma_errors': [self.use_arma_errors],
            'seasonal_periods': [[]],
        }

        if self.use_trend is not True:  # False or None
            allowed_combinations.append({
                **base_combination,
                **{
                    'use_trend': [False],
                    'use_damped_trend': [False],  # Damped trend must be False when trend is False
                }
            })

        if self.use_trend is not False:  # True or None
            allowed_combinations.append({
                **base_combination,
                **{
                    'use_trend': [True],
                    'use_damped_trend': self.__prepare_component_boolean_combinations(self.use_damped_trend),
                }
            })
        return ParameterGrid(allowed_combinations)

    @staticmethod
    def __prepare_component_boolean_combinations(param):
        combinations = [param]
        if param is None:
            combinations = [False, True]
        return combinations

    def _normalize_seasonal_periods_to_type(self, seasonal_periods, dtype):
        """Validates seasonal periods and normalizes them

        Normalization ensures periods are of proper type, unique and sorted.
        """
        if seasonal_periods is not None:
            try:
                seasonal_periods = c1d(check_array(seasonal_periods, ensure_2d=False, force_all_finite=True,
                                                   ensure_min_samples=0,
                                                   copy=True, dtype=dtype))
            except Exception as validation_exception:
                self.context.get_exception_handler().exception("seasonal_periods definition is invalid",
                                                               Exception,
                                                               previous_exception=validation_exception)

            seasonal_periods = np.unique(seasonal_periods)
            if len(seasonal_periods[np.where(seasonal_periods <= 1)]) > 0:
                self.context.get_exception_handler().warn(
                    "All seasonal periods should be values greater than 1. "
                    "Ignoring all seasonal period values that do not meet this condition.",
                    Warning
                )
            seasonal_periods = seasonal_periods[np.where(seasonal_periods > 1)]
            seasonal_periods.sort()
            if len(seasonal_periods) == 0:
                seasonal_periods = None
        return seasonal_periods    

    def _normalize_seasonal_periods(self, seasonal_periods):
        return self._normalize_seasonal_periods_to_type(seasonal_periods, dtype=float)

    def _do_fit(self, y):
        """Checks various model combinations to find best one by AIC"""
        components_grid = self._prepare_non_seasonal_components_grid()
        non_seasonal_model = self._choose_model_from_possible_component_settings(y, components_grid=components_grid)
        harmonics_choosing_strategy = self.context.create_harmonics_choosing_strategy()
        chosen_harmonics = harmonics_choosing_strategy.choose(y, self.create_most_complex_components())
        components_grid = self._prepare_components_grid(seasonal_harmonics=chosen_harmonics)
        seasonal_model = self._choose_model_from_possible_component_settings(y, components_grid=components_grid)

        if non_seasonal_model.aic < seasonal_model.aic:
            return non_seasonal_model

        return seasonal_model

    def create_most_complex_components(self):
        """Creates model components for the most complex model without ARMA residuals modelling"""
        components = dict(
            use_box_cox=self.use_box_cox is not False,
            use_trend=self.use_trend is not False,
            use_damped_trend=self.use_damped_trend is not False,
            seasonal_periods=self.seasonal_periods,
            use_arma_errors=False,
        )
        return self.context.create_components(**components)