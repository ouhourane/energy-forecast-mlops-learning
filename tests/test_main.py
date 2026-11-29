from energy_forecast_mlops_learning import main


def test_main_displays_expected_message(capsys) -> None:
    main()

    captured = capsys.readouterr()

    assert captured.out.strip() == "Hello from energy-forecast-mlops-learning!"
