import os
from dotenv import load_dotenv
import pandas as pd
from sqlalchemy import create_engine
import matplotlib.pyplot as plt
import seaborn as sns
import phik

class DataProcessor:
    def load_data(self):
        load_dotenv()

        db_host = os.getenv('DB_HOST')
        db_port = os.getenv('DB_PORT') 
        db_pwd = os.getenv('DB_PWD')
        db_name = os.getenv('DB_NAME')
        db_user = os.getenv('DB_USER')

        db_config = {'user': db_user, # имя пользователя
             'pwd': db_pwd, # пароль
             'host': db_host,
             'port': db_port, # порт подключения
             'db': db_name # название базы данных
             }
        
        connection_string = 'postgresql://{}:{}@{}:{}/{}'.format(
            db_config['user'],
            db_config['pwd'],
            db_config['host'],
            db_config['port'],
            db_config['db'],
        )

        engine = create_engine(connection_string)

        query = '''
select user_id,
        device_type_canonical,
        order_id,
        created_dt_msk as oredr_dt,
        created_ts_msk as order_ts,
        currency_code,
        revenue,
        tickets_count,
        created_dt_msk::date - lag(created_dt_msk::date) over(partition by user_id order by created_dt_msk) as days_since_prev,
        event_id,
        event_name_code as event_name,
        event_type_main,
        service_name, 
        region_name,
        city_name
from afisha.purchases
join afisha.events using(event_id)
join afisha.city using(city_id)
join afisha.regions using(region_id)
where (device_type_canonical = 'mobile' or device_type_canonical = 'desktop')and event_type_main != 'фильм'
order by user_id
'''
        #преобразуем скрипт в датафрейм
        df = pd.read_sql_query(query, con=engine)

        #сразу заменим опечатку в названии столбца oredr_dt на order_dt
        df = df.rename(columns={"oredr_dt": "order_dt"})

        return df

    def load_kz_data(self, path):
        #создадим датафрейм из файла с курсом валюты тенге и выведем базовую инфу про него
        kz_data = pd.read_csv(path)
        return kz_data
    
    def prework_with_data(self, df, kz_data):
        kz_data["data"] = pd.to_datetime(kz_data["data"], format="%Y-%m-%d")
        rate_by_date = kz_data.set_index("data")["curs"]
        order_rates = df["order_dt"].map(rate_by_date)

        is_kzt = df["currency_code"] == "kzt"
        df["revenue_rub"] = df["revenue"]
        df.loc[is_kzt, "revenue_rub"] = (
            df.loc[is_kzt, "revenue"] / 100 * order_rates.loc[is_kzt]
        )

        df["days_since_prev"] = df["days_since_prev"].astype("Int16")

        duplicate_cols = [
            "user_id",
            "tickets_count",
            "order_ts",
            "event_id",
            "event_name",
            "revenue_rub",
            "device_type_canonical",
        ]
        df = df.drop_duplicates(subset=duplicate_cols)
        df = df.loc[df["revenue_rub"] >= 0]

        p99 = df["revenue_rub"].quantile(0.99)
        df_filtered = df[df['revenue_rub'] <= p99]

        return df_filtered
    def revenue_rub_plots(self, df_filtered):
        df_filtered['revenue_rub'].hist(bins=20, range=(0, 5000), figsize=(12, 5))

        plt.title('Распределение значений столбца revenue_rub')
        plt.xlabel('Размер выручки в рублях')
        plt.ylabel('Количество значений')

        plt.show()


        df_filtered.boxplot(column='revenue_rub', vert=False)

        plt.xlabel("Выручка за заказ")
        plt.show()
    def tickets_plot(self, df):
        #посмотрим сколько значений превышает 99 квантиль
        tickets_quantile99 = df[df['tickets_count'] > df['tickets_count'].quantile(0.99)]['tickets_count'].count()

        tickets_percentage = tickets_quantile99 / df.shape[0]

        df["tickets_count"].value_counts().sort_index().plot.bar()
        plt.xlabel("Число билетов в заказе")
        plt.ylabel("Количество заказов")
        plt.show()
    
    def user_profile(self, df_filtered):
        """Собирает профили и пересчитывает интервалы по очищенным заказам."""
        df_filtered = df_filtered.sort_values(["order_ts", "order_id"])
        order_dates = df_filtered["order_dt"].dt.normalize()
        df_filtered["days_since_prev"] = (
            order_dates.groupby(df_filtered["user_id"]).diff().dt.days.astype("Int16")
        )

        user_df = df_filtered.groupby("user_id", as_index=False).agg(
            first_order_date=("order_dt", "min"),
            last_order_date=("order_dt", "max"),
            first_order_device=("device_type_canonical", "first"),
            first_order_region=("region_name", "first"),
            first_event=("event_type_main", "first"),
            order_count=("order_id", "count"),
            avg_revenue=("revenue_rub", "mean"), 
            avg_interval=("days_since_prev", "mean")
        )

        #добавим столбец is_two(True - пользователь совершил 2 и более заказов, False - пользователь совершил 1 заказ)
        user_df['is_two'] = user_df['order_count'] >= 2

        return user_df
    
    def filter_profiles(self, user_df):
        """Оставляет профили с числом заказов не выше 99-го перцентиля."""
        profile_p99 = user_df["order_count"].quantile(0.99)
        return user_df.loc[user_df["order_count"] <= profile_p99]

    def retention_by_segment(self, user_df, segment_col):
        user_count = user_df[segment_col].value_counts()
        user_count_share = user_df[segment_col].value_counts(normalize=True)

        user_more_than2 = user_df.groupby(segment_col)['is_two'].sum()
        user_more_than2_share = user_df.groupby(segment_col)['is_two'].mean()

        return user_count, user_count_share, user_more_than2, user_more_than2_share
    
    def retention_by_weekday(self, user_df):
        """Возвращает долю повторных покупателей по дню первого заказа."""
        weekday_names = (
            "понедельник", "вторник", "среда", "четверг",
            "пятница", "суббота", "воскресенье",
        )
        weekday = user_df["first_order_date"].dt.dayofweek
        weekday_rates = user_df.groupby(weekday)["is_two"].mean()
        return weekday_rates.rename(index=dict(enumerate(weekday_names)))

    def plot_retention(self, retention, segment_col):
        retention.plot.bar(figsize=(12, 5))

        plt.xlabel(segment_col)
        plt.ylabel('Доля пользователей с заказами >= 2')
        plt.title(f'График зависимости доли пользователей с заказами >= 2 от {segment_col}')

        plt.show()

    def check_hyposes(self, user_df, top_regions):
        _, _, _, event_retention = self.retention_by_segment(user_df, "first_event")

        in_top_regions = user_df["first_order_region"].isin(top_regions)
        region_retention = user_df.groupby(in_top_regions)["is_two"].mean()

        results = pd.DataFrame({
            "Гипотеза": ["Спорт > концерты", "Топ-10 регионов > остальные"],
            "Доля первой группы, %": [
                event_retention.loc["спорт"] * 100,
                region_retention.loc[True] * 100,
            ],
            "Доля второй группы, %": [
                event_retention.loc["концерты"] * 100,
                region_retention.loc[False] * 100,
            ],
        })

        results["Разница, п. п."] = (
            results["Доля первой группы, %"] - results["Доля второй группы, %"]
        )
        results["Поддерживается в выборке"] = results["Разница, п. п."] > 0
        return results

    def correlation_with_orders(self, user_df, *, group_orders=False):
        data = user_df.drop(columns="user_id")
        target = "order_count"

        if group_orders:
            target = "order_segment"
            data[target] = pd.cut(
                data["order_count"],
                bins=[0, 1, 2, 4, float("inf")],
                labels=["1", "2", "3–4", "5+"],
            )

        matrix = data.phik_matrix(
            interval_cols=["order_count", "avg_revenue", "avg_interval"]
        )

        return (
            matrix[[target]]
            .drop(index=target)
            .sort_values(by=target, ascending=False)
        )
    def plot_phik_heatmap(self, correlations, title):
        fig, ax = plt.subplots(figsize=(7, 5))

        sns.heatmap(
            correlations,
            annot=True,
            fmt=".3f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar_kws={"label": "PhiK"},
            ax=ax,
        )

        ax.set(title=title, ylabel="Признак профиля")
        fig.tight_layout()
        plt.show()