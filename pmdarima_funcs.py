"""مولّد تلقائياً — مكتبة pmdarima لـ APL.

نماذج ARIMA التلقائية.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية pmdarima، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

PMDARIMA_FUNCS = {
    "بيمداريما_أساس_أساس_ARIMA": "pmdarima.base.BaseARIMA",
    "بيمداريما_أساس_أساس_ARIMA_بريديكت": "pmdarima.base.BaseARIMA.predict",
    "بيمداريما_أساس_أساس_ARIMA_بريديكت_ين_عينة": "pmdarima.base.BaseARIMA.predict_in_sample",
    "بيمداريما_أساس_أساس_ARIMA_حدّث": "pmdarima.base.BaseARIMA.update",
    "بيمداريما_أساس_أساس_ARIMA_ضبط_بريديكت_ريكويست": "pmdarima.base.BaseARIMA.set_predict_request",
    "بيمداريما_أساس_أساس_ARIMA_فيت": "pmdarima.base.BaseARIMA.fit",
    "بيمداريما_أساس_أساس_ARIMA_فيت_بريديكت": "pmdarima.base.BaseARIMA.fit_predict",
    "بيمداريما_اريما_اريما_ARIMA": "pmdarima.arima.arima.ARIMA",
    "بيمداريما_اريما_اريما_ARIMA_إلى_قاموس": "pmdarima.arima.arima.ARIMA.to_dict",
    "بيمداريما_اريما_اريما_ARIMA_اربارامس": "pmdarima.arima.arima.ARIMA.arparams",
    "بيمداريما_اريما_اريما_ARIMA_اروتس": "pmdarima.arima.arima.ARIMA.arroots",
    "بيمداريما_اريما_اريما_ARIMA_بارامس": "pmdarima.arima.arima.ARIMA.params",
    "بيمداريما_اريما_اريما_ARIMA_بريديكت": "pmdarima.arima.arima.ARIMA.predict",
    "بيمداريما_اريما_اريما_ARIMA_بريديكت_ين_عينة": "pmdarima.arima.arima.ARIMA.predict_in_sample",
    "بيمداريما_اريما_اريما_ARIMA_بس": "pmdarima.arima.arima.ARIMA.bse",
    "بيمداريما_اريما_اريما_ARIMA_بفالويس": "pmdarima.arima.arima.ARIMA.pvalues",
    "بيمداريما_اريما_اريما_ARIMA_بلوت_دياجنوستيكس": "pmdarima.arima.arima.ARIMA.plot_diagnostics",
    "بيمداريما_اريما_اريما_ARIMA_بيك": "pmdarima.arima.arima.ARIMA.bic",
    "بيمداريما_اريما_اريما_ARIMA_حدّث": "pmdarima.arima.arima.ARIMA.update",
    "بيمداريما_اريما_اريما_ARIMA_دف_ريسيد": "pmdarima.arima.arima.ARIMA.df_resid",
    "بيمداريما_اريما_اريما_ARIMA_دف_موديل": "pmdarima.arima.arima.ARIMA.df_model",
    "بيمداريما_اريما_اريما_ARIMA_ريسيد": "pmdarima.arima.arima.ARIMA.resid",
    "بيمداريما_اريما_اريما_ARIMA_سوماري": "pmdarima.arima.arima.ARIMA.summary",
    "بيمداريما_اريما_اريما_ARIMA_ضبط_بريديكت_ريكويست": "pmdarima.arima.arima.ARIMA.set_predict_request",
    "بيمداريما_اريما_اريما_ARIMA_فيت": "pmdarima.arima.arima.ARIMA.fit",
    "بيمداريما_اريما_اريما_ARIMA_فيتيدفالويس": "pmdarima.arima.arima.ARIMA.fittedvalues",
    "بيمداريما_اريما_اريما_ARIMA_كونف_صحيح": "pmdarima.arima.arima.ARIMA.conf_int",
    "بيمداريما_اريما_اريما_ARIMA_مابارامس": "pmdarima.arima.arima.ARIMA.maparams",
    "بيمداريما_اريما_اريما_ARIMA_ماروتس": "pmdarima.arima.arima.ARIMA.maroots",
    "بيمداريما_اريما_اريما_ARIMA_هقيك": "pmdarima.arima.arima.ARIMA.hqic",
    "بيمداريما_اريما_اريما_ARIMA_وب": "pmdarima.arima.arima.ARIMA.oob",
    "بيمداريما_اريما_اريما_ARIMA_يك": "pmdarima.arima.arima.ARIMA.aic",
    "بيمداريما_اريما_اريما_ARIMA_يك_2": "pmdarima.arima.arima.ARIMA.aicc",
    "بيمداريما_اريما_اريما_ARM_اتو_MA": "pmdarima.arima.arima.ARMAtoMA",
    "بيمداريما_اريما_اوتو_اوتو_ARIMA": "pmdarima.arima.auto.AutoARIMA",
    "بيمداريما_اريما_اوتو_اوتو_ARIMA_بريديكت": "pmdarima.arima.auto.AutoARIMA.predict",
    "بيمداريما_اريما_اوتو_اوتو_ARIMA_بريديكت_ين_عينة": "pmdarima.arima.auto.AutoARIMA.predict_in_sample",
    "بيمداريما_اريما_اوتو_اوتو_ARIMA_حدّث": "pmdarima.arima.auto.AutoARIMA.update",
    "بيمداريما_اريما_اوتو_اوتو_ARIMA_سوماري": "pmdarima.arima.auto.AutoARIMA.summary",
    "بيمداريما_اريما_اوتو_اوتو_ARIMA_ضبط_بريديكت_ريكويست": "pmdarima.arima.auto.AutoARIMA.set_predict_request",
    "بيمداريما_اريما_اوتو_اوتو_ARIMA_فيت": "pmdarima.arima.auto.AutoARIMA.fit",
    "بيمداريما_اريما_اوتو_اوتو_اريما": "pmdarima.arima.auto.auto_arima",
    "بيمداريما_اريما_اوتو_ستيبويس_كونتيكست": "pmdarima.arima.auto.StepwiseContext",
    "بيمداريما_اريما_اوتو_ستيبويس_كونتيكست_جلب_نوع": "pmdarima.arima.auto.StepwiseContext.get_type",
    "بيمداريما_اريما_ستاتيوناريتي_ADF_تيست": "pmdarima.arima.stationarity.ADFTest",
    "بيمداريما_اريما_ستاتيوناريتي_ADF_تيست_شاولد_ديف": "pmdarima.arima.stationarity.ADFTest.should_diff",
    "بيمداريما_اريما_ستاتيوناريتي_KPSS_تيست": "pmdarima.arima.stationarity.KPSSTest",
    "بيمداريما_اريما_ستاتيوناريتي_KPSS_تيست_شاولد_ديف": "pmdarima.arima.stationarity.KPSSTest.should_diff",
    "بيمداريما_اريما_ستاتيوناريتي_PP_تيست": "pmdarima.arima.stationarity.PPTest",
    "بيمداريما_اريما_ستاتيوناريتي_PP_تيست_شاولد_ديف": "pmdarima.arima.stationarity.PPTest.should_diff",
    "بيمداريما_اريما_سيسوناليتي_CH_تيست": "pmdarima.arima.seasonality.CHTest",
    "بيمداريما_اريما_سيسوناليتي_CH_تيست_يستيمات_سيسونال_ديفيرينسينج_تيرم": "pmdarima.arima.seasonality.CHTest.estimate_seasonal_differencing_term",
    "بيمداريما_اريما_سيسوناليتي_OCSB_تيست": "pmdarima.arima.seasonality.OCSBTest",
    "بيمداريما_اريما_سيسوناليتي_OCSB_تيست_يستيمات_سيسونال_ديفيرينسينج_تيرم": "pmdarima.arima.seasonality.OCSBTest.estimate_seasonal_differencing_term",
    "بيمداريما_اريما_سيسوناليتي_ديكومبوس": "pmdarima.arima.seasonality.decompose",
    "بيمداريما_اريما_وتيلس_نديفس": "pmdarima.arima.utils.ndiffs",
    "بيمداريما_اريما_وتيلس_نسديفس": "pmdarima.arima.utils.nsdiffs",
    "بيمداريما_اريما_وتيلس_هل_كونستانت": "pmdarima.arima.utils.is_constant",
    "بيمداريما_بريبروسيسينج_أساس_أساس_ترانسفورمير": "pmdarima.preprocessing.base.BaseTransformer",
    "بيمداريما_بريبروسيسينج_أساس_أساس_ترانسفورمير_ترانسفورم": "pmdarima.preprocessing.base.BaseTransformer.transform",
    "بيمداريما_بريبروسيسينج_أساس_أساس_ترانسفورمير_فيت": "pmdarima.preprocessing.base.BaseTransformer.fit",
    "بيمداريما_بريبروسيسينج_أساس_أساس_ترانسفورمير_فيت_ترانسفورم": "pmdarima.preprocessing.base.BaseTransformer.fit_transform",
    "بيمداريما_بريبروسيسينج_أساس_وبداتابل_ميكسين": "pmdarima.preprocessing.base.UpdatableMixin",
    "بيمداريما_بريبروسيسينج_أساس_وبداتابل_ميكسين_حدّث_اند_ترانسفورم": "pmdarima.preprocessing.base.UpdatableMixin.update_and_transform",
    "بيمداريما_بريبروسيسينج_يكسوج_أساس_أساس_يكسوج_ترانسفورمير": "pmdarima.preprocessing.exog.base.BaseExogTransformer",
    "بيمداريما_بريبروسيسينج_يكسوج_أساس_أساس_يكسوج_فيتوريزير": "pmdarima.preprocessing.exog.base.BaseExogFeaturizer",
    "بيمداريما_بريبروسيسينج_يكسوج_أساس_أساس_يكسوج_فيتوريزير_ترانسفورم": "pmdarima.preprocessing.exog.base.BaseExogFeaturizer.transform",
    "بيمداريما_بريبروسيسينج_يكسوج_أساس_أساس_يكسوج_فيتوريزير_ضبط_ترانسفورم_ريكويست": "pmdarima.preprocessing.exog.base.BaseExogFeaturizer.set_transform_request",
    "بيمداريما_بريبروسيسينج_يكسوج_داتيس_تاريخ_فيتوريزير": "pmdarima.preprocessing.exog.dates.DateFeaturizer",
    "بيمداريما_بريبروسيسينج_يكسوج_داتيس_تاريخ_فيتوريزير_ترانسفورم": "pmdarima.preprocessing.exog.dates.DateFeaturizer.transform",
    "بيمداريما_بريبروسيسينج_يكسوج_داتيس_تاريخ_فيتوريزير_ضبط_ترانسفورم_ريكويست": "pmdarima.preprocessing.exog.dates.DateFeaturizer.set_transform_request",
    "بيمداريما_بريبروسيسينج_يكسوج_داتيس_تاريخ_فيتوريزير_فيت": "pmdarima.preprocessing.exog.dates.DateFeaturizer.fit",
    "بيمداريما_بريبروسيسينج_يكسوج_فاورير_فاورير_فيتوريزير": "pmdarima.preprocessing.exog.fourier.FourierFeaturizer",
    "بيمداريما_بريبروسيسينج_يكسوج_فاورير_فاورير_فيتوريزير_ترانسفورم": "pmdarima.preprocessing.exog.fourier.FourierFeaturizer.transform",
    "بيمداريما_بريبروسيسينج_يكسوج_فاورير_فاورير_فيتوريزير_حدّث_اند_ترانسفورم": "pmdarima.preprocessing.exog.fourier.FourierFeaturizer.update_and_transform",
    "بيمداريما_بريبروسيسينج_يكسوج_فاورير_فاورير_فيتوريزير_ضبط_ترانسفورم_ريكويست": "pmdarima.preprocessing.exog.fourier.FourierFeaturizer.set_transform_request",
    "بيمداريما_بريبروسيسينج_يكسوج_فاورير_فاورير_فيتوريزير_فيت": "pmdarima.preprocessing.exog.fourier.FourierFeaturizer.fit",
    "بيمداريما_بريبروسيسينج_يندوج_أساس_أساس_يندوج_ترانسفورمير": "pmdarima.preprocessing.endog.base.BaseEndogTransformer",
    "بيمداريما_بريبروسيسينج_يندوج_أساس_أساس_يندوج_ترانسفورمير_ينفيرس_ترانسفورم": "pmdarima.preprocessing.endog.base.BaseEndogTransformer.inverse_transform",
    "بيمداريما_بريبروسيسينج_يندوج_بوكسكوكس_بوكس_كوكس_يندوج_ترانسفورمير": "pmdarima.preprocessing.endog.boxcox.BoxCoxEndogTransformer",
    "بيمداريما_بريبروسيسينج_يندوج_بوكسكوكس_بوكس_كوكس_يندوج_ترانسفورمير_ترانسفورم": "pmdarima.preprocessing.endog.boxcox.BoxCoxEndogTransformer.transform",
    "بيمداريما_بريبروسيسينج_يندوج_بوكسكوكس_بوكس_كوكس_يندوج_ترانسفورمير_فيت": "pmdarima.preprocessing.endog.boxcox.BoxCoxEndogTransformer.fit",
    "بيمداريما_بريبروسيسينج_يندوج_بوكسكوكس_بوكس_كوكس_يندوج_ترانسفورمير_ينفيرس_ترانسفورم": "pmdarima.preprocessing.endog.boxcox.BoxCoxEndogTransformer.inverse_transform",
    "بيمداريما_بريبروسيسينج_يندوج_سجل_سجل_يندوج_ترانسفورمير": "pmdarima.preprocessing.endog.log.LogEndogTransformer",
    "بيمداريما_بريبروسيسينج_يندوج_سجل_سجل_يندوج_ترانسفورمير_ترانسفورم": "pmdarima.preprocessing.endog.log.LogEndogTransformer.transform",
    "بيمداريما_بريبروسيسينج_يندوج_سجل_سجل_يندوج_ترانسفورمير_جلب_بارامس": "pmdarima.preprocessing.endog.log.LogEndogTransformer.get_params",
    "بيمداريما_بريبروسيسينج_يندوج_سجل_سجل_يندوج_ترانسفورمير_فيت": "pmdarima.preprocessing.endog.log.LogEndogTransformer.fit",
    "بيمداريما_بريبروسيسينج_يندوج_سجل_سجل_يندوج_ترانسفورمير_ينفيرس_ترانسفورم": "pmdarima.preprocessing.endog.log.LogEndogTransformer.inverse_transform",
    "بيمداريما_بيبيلين_بيبيلين": "pmdarima.pipeline.Pipeline",
    "بيمداريما_بيبيلين_بيبيلين_بريديكت": "pmdarima.pipeline.Pipeline.predict",
    "بيمداريما_بيبيلين_بيبيلين_بريديكت_ين_عينة": "pmdarima.pipeline.Pipeline.predict_in_sample",
    "بيمداريما_بيبيلين_بيبيلين_ترانسفورم": "pmdarima.pipeline.Pipeline.transform",
    "بيمداريما_بيبيلين_بيبيلين_حدّث": "pmdarima.pipeline.Pipeline.update",
    "بيمداريما_بيبيلين_بيبيلين_سوماري": "pmdarima.pipeline.Pipeline.summary",
    "بيمداريما_بيبيلين_بيبيلين_ضبط_بريديكت_ريكويست": "pmdarima.pipeline.Pipeline.set_predict_request",
    "بيمداريما_بيبيلين_بيبيلين_ضبط_ترانسفورم_ريكويست": "pmdarima.pipeline.Pipeline.set_transform_request",
    "بيمداريما_بيبيلين_بيبيلين_فيت": "pmdarima.pipeline.Pipeline.fit",
    "بيمداريما_داتاسيتس_اوسبير_حمّل_اوسبير": "pmdarima.datasets.ausbeer.load_ausbeer",
    "بيمداريما_داتاسيتس_اوستريس_حمّل_اوستريس": "pmdarima.datasets.austres.load_austres",
    "بيمداريما_داتاسيتس_تيلور_حمّل_تيلور": "pmdarima.datasets.taylor.load_taylor",
    "بيمداريما_داتاسيتس_جاسولين_حمّل_جاسولين": "pmdarima.datasets.gasoline.load_gasoline",
    "بيمداريما_داتاسيتس_ستوكس_حمّل_مسفت": "pmdarima.datasets.stocks.load_msft",
    "بيمداريما_داتاسيتس_سونسبوتس_حمّل_سونسبوتس": "pmdarima.datasets.sunspots.load_sunspots",
    "بيمداريما_داتاسيتس_لينكس_حمّل_لينكس": "pmdarima.datasets.lynx.load_lynx",
    "بيمداريما_داتاسيتس_هيرترات_حمّل_هيرترات": "pmdarima.datasets.heartrate.load_heartrate",
    "بيمداريما_داتاسيتس_وليرنق_حمّل_وليرنق": "pmdarima.datasets.woolyrnq.load_woolyrnq",
    "بيمداريما_داتاسيتس_وينيند_حمّل_وينيند": "pmdarima.datasets.wineind.load_wineind",
    "بيمداريما_داتاسيتس_يرباسينجيرس_حمّل_يرباسينجيرس": "pmdarima.datasets.airpassengers.load_airpassengers",
    "بيمداريما_ديكوراتورس_ديبريكاتيد": "pmdarima.decorators.deprecated",
    "بيمداريما_سيتوب_مودول": "pmdarima.setup_module",
    "بيمداريما_كومبات_بيتيست_بيتيست_خطأ_نص": "pmdarima.compat.pytest.pytest_error_str",
    "بيمداريما_كومبات_بيتيست_بيتيست_وارنينج_ميساجيس": "pmdarima.compat.pytest.pytest_warning_messages",
    "بيمداريما_كومبات_بيتيست_ريسيس": "pmdarima.compat.pytest.raises",
    "بيمداريما_كومبات_ستاتسموديلس_بيند_دف_موديل": "pmdarima.compat.statsmodels.bind_df_model",
    "بيمداريما_كومبات_ستاتسموديلس_تشيك_سيسونال_وردير": "pmdarima.compat.statsmodels.check_seasonal_order",
    "بيمداريما_كومبات_سكليرن_تشيك_هل_فيتيد": "pmdarima.compat.sklearn.check_is_fitted",
    "بيمداريما_كومبات_سكليرن_ساف_ينديكسينج": "pmdarima.compat.sklearn.safe_indexing",
    "بيمداريما_كومبات_سكليرن_يف_ديليجات_يملك_ميثود": "pmdarima.compat.sklearn.if_delegate_has_method",
    "بيمداريما_كومبات_ماتبلوتليب_جلب_كومباتيبل_بيبلوت": "pmdarima.compat.matplotlib.get_compatible_pyplot",
    "بيمداريما_كومبات_ماتبلوتليب_مبل_هيست_ارج": "pmdarima.compat.matplotlib.mpl_hist_arg",
    "بيمداريما_كونتيكست_ماناجيرس_يكسيبت_اند_ريريس": "pmdarima.context_managers.except_and_reraise",
    "بيمداريما_ميتريكس_سماب": "pmdarima.metrics.smape",
    "بيمداريما_وارنينجس_موديل_فيت_وارنينج": "pmdarima.warnings.ModelFitWarning",
    "بيمداريما_وتيلس_اري_اس_سيريس": "pmdarima.utils.array.as_series",
    "بيمداريما_وتيلس_اري_تشيك_يكسوج": "pmdarima.utils.array.check_exog",
    "بيمداريما_وتيلس_اري_تشيك_يندوج": "pmdarima.utils.array.check_endog",
    "بيمداريما_وتيلس_اري_ديف": "pmdarima.utils.array.diff",
    "بيمداريما_وتيلس_اري_ديف_ينف": "pmdarima.utils.array.diff_inv",
    "بيمداريما_وتيلس_اري_ك": "pmdarima.utils.array.c",
    "بيمداريما_وتيلس_اري_هل_يتيرابل": "pmdarima.utils.array.is_iterable",
    "بيمداريما_وتيلس_جلب_كالابل": "pmdarima.utils.get_callable",
    "بيمداريما_وتيلس_فيسواليزاتيون_اوتوكور_بلوت": "pmdarima.utils.visualization.autocorr_plot",
    "بيمداريما_وتيلس_فيسواليزاتيون_بلوت_اكف": "pmdarima.utils.visualization.plot_acf",
    "بيمداريما_وتيلس_فيسواليزاتيون_بلوت_باكف": "pmdarima.utils.visualization.plot_pacf",
    "بيمداريما_وتيلس_فيسواليزاتيون_تسديسبلي": "pmdarima.utils.visualization.tsdisplay",
    "بيمداريما_وتيلس_فيسواليزاتيون_ديكومبوسيد_بلوت": "pmdarima.utils.visualization.decomposed_plot",
    "بيمداريما_وتيلس_ميتايستيماتورس_يف_يملك_ديليجات": "pmdarima.utils.metaestimators.if_has_delegate",
    "بيمداريما_وتيلس_ورابيد_اكف": "pmdarima.utils.wrapped.acf",
    "بيمداريما_وتيلس_ورابيد_باكف": "pmdarima.utils.wrapped.pacf",
    "بيمداريما_وتيلس_ورابيد_ينهيريتدوك": "pmdarima.utils.wrapped.inheritdoc",
}

PMDARIMA_CONSTS = {
}

IMPORT_MODULES = ['pmdarima', 'pmdarima.arima.approx', 'pmdarima.arima.arima', 'pmdarima.arima.auto', 'pmdarima.arima.seasonality', 'pmdarima.arima.stationarity', 'pmdarima.arima.utils', 'pmdarima.base', 'pmdarima.compat.matplotlib', 'pmdarima.compat.pytest', 'pmdarima.compat.sklearn', 'pmdarima.compat.statsmodels', 'pmdarima.context_managers', 'pmdarima.datasets.airpassengers', 'pmdarima.datasets.ausbeer', 'pmdarima.datasets.austres', 'pmdarima.datasets.gasoline', 'pmdarima.datasets.heartrate', 'pmdarima.datasets.lynx', 'pmdarima.datasets.stocks', 'pmdarima.datasets.sunspots', 'pmdarima.datasets.taylor', 'pmdarima.datasets.wineind', 'pmdarima.datasets.woolyrnq', 'pmdarima.decorators', 'pmdarima.metrics', 'pmdarima.pipeline', 'pmdarima.preprocessing.base', 'pmdarima.preprocessing.endog.base', 'pmdarima.preprocessing.endog.boxcox', 'pmdarima.preprocessing.endog.log', 'pmdarima.preprocessing.exog.base', 'pmdarima.preprocessing.exog.dates', 'pmdarima.preprocessing.exog.fourier', 'pmdarima.utils', 'pmdarima.utils.array', 'pmdarima.utils.metaestimators', 'pmdarima.utils.visualization', 'pmdarima.utils.wrapped', 'pmdarima.warnings']
IMPORT_CHECK = r"(?<![\w.])(?:pmdarima)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

PMDARIMA_HELP = [
    "# pmdarima - نماذج ARIMA التلقائية",
]

_PMDARIMA_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _pmdarima_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in PMDARIMA_CONSTS:
        return PMDARIMA_CONSTS[word]
    if word in PMDARIMA_FUNCS:
        return PMDARIMA_FUNCS[word] + (open_paren or "")
    return match.group(0)


def PMDARIMA_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _PMDARIMA_TOKEN.sub(_pmdarima_replace, text)
