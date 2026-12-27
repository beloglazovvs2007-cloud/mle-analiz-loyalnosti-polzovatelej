from src.processing import DataProcessor


def main():
    processor = DataProcessor()

    orders = processor.load_data()
    rates = processor.load_kz_data("data/final_tickets_tenge_df.csv")
    clean_orders = processor.prework_with_data(orders, rates)

    user_df = processor.user_profile(clean_orders)
    profiles = processor.filter_profiles(user_df)

    _, _, _, device_rates = processor.retention_by_segment(
        profiles, "first_order_device"
    )
    _, _, _, event_rates = processor.retention_by_segment(profiles, "first_event")
    region_counts, _, _, region_rates = processor.retention_by_segment(
        profiles, "first_order_region"
    )

    top_regions = region_counts.nlargest(10).index
    top_region_rates = region_rates.loc[top_regions]
    segments = (
        ("Устройство первого заказа", device_rates),
        ("Тип первого мероприятия", event_rates),
        ("Регион первого мероприятия (топ-10)", top_region_rates),
    )

    weekday_rates = processor.retention_by_weekday(profiles)
    best_day = weekday_rates.idxmax()
    lowest_day = weekday_rates.idxmin()

    hypotheses = processor.check_hyposes(profiles, top_regions)
    order_corr = processor.correlation_with_orders(profiles)
    segment_corr = processor.correlation_with_orders(profiles, group_orders=True)

    excluded_orders = len(orders) - len(clean_orders)
    excluded_profiles = len(user_df) - len(profiles)

    print("\nИТОГОВЫЙ ОТЧЁТ")
    print(f"Загружено заказов — {len(orders):,}")
    print(f"После предобработки — {len(clean_orders):,}")
    print(
        f"Исключено заказов — {excluded_orders:,} "
        f"({excluded_orders / len(orders):.2%})"
    )
    print(f"Построено профилей — {len(user_df):,}")
    print(
        f"Исключено по числу заказов — {excluded_profiles:,} "
        f"({excluded_profiles / len(user_df):.2%})"
    )
    print(f"Осталось профилей для анализа — {len(profiles):,}")
    print(f"Медиана числа заказов — {profiles['order_count'].median():g}")
    print(f"Доля пользователей с повторным заказом — {profiles['is_two'].mean():.2%}")

    print("\nЛидеры по доле повторных покупателей")
    for title, retention in segments:
        print(f"{title} — {retention.idxmax()} ({retention.max():.2%})")

    print(
        f"День первого заказа с наибольшей долей — "
        f"{best_day} ({weekday_rates.loc[best_day]:.2%})"
    )
    print(
        f"День первого заказа с наименьшей долей — "
        f"{lowest_day} ({weekday_rates.loc[lowest_day]:.2%})"
    )

    print("\nПроверка продуктовых гипотез")
    print(hypotheses.round(2).to_string(index=False))

    print("\nНаиболее связанные признаки по PhiK")
    for title, correlations in (
        ("Число заказов", order_corr),
        ("Сегмент по числу заказов", segment_corr),
    ):
        strongest = correlations.drop(
            index=["order_count", "is_two"], errors="ignore"
        )
        print(f"\n{title}")
        print(strongest.head(3).round(3).to_string())

    print(
        "\nРекомендация — протестировать подборки мероприятий после первого "
        "мобильного заказа и измерять долю вторых заказов за одинаковый срок."
    )

    processor.revenue_rub_plots(clean_orders)
    processor.tickets_plot(orders)

    for title, retention in segments:
        processor.plot_retention(retention.sort_values(ascending=False), title)

    processor.plot_phik_heatmap(segment_corr, "PhiK по сегментам числа заказов")


if __name__ == "__main__":
    main()