from src.preprocessing import combine_subject_body, extract_urls, strip_html


def test_strip_html_removes_tags():
    text = '<p>Hello <b>world</b></p>'
    assert 'Hello world' in strip_html(text)


def test_extract_urls_handles_http_links():
    text = 'Visit https://example.com now and http://tinyurl.com/abc'
    urls = extract_urls(text)
    assert len(urls) == 2


def test_combine_subject_body_returns_text():
    result = combine_subject_body('Urgent account check', 'Verify your password immediately.')
    assert 'urgent' in result.lower()
    assert 'password' in result.lower()
