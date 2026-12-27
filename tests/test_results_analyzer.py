from analysis.results import analyze_experiment_results


def test_no_result_csv_returns_message_instead_of_empty_graph(tmp_path):
    result = analyze_experiment_results(tmp_path)
    assert result["status"] == "no_data"
    assert result["message"] == "결과 데이터 없음"
    assert result["figures"] == []

