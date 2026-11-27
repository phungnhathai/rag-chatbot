package com.coverquotes.data

val DEFAULT_QUOTES = listOf(
    "Có công mài sắt, có ngày nên kim." to "Tục ngữ",
    "Đi một ngày đàng, học một sàng khôn." to "Tục ngữ",
    "Thất bại là mẹ thành công." to "Tục ngữ",
    "Không có gì quý hơn độc lập, tự do." to "Hồ Chí Minh",
    "Hành trình vạn dặm bắt đầu từ một bước chân." to "Lão Tử",
    "Simplicity is the ultimate sophistication." to "Leonardo da Vinci",
    "Well done is better than well said." to "Benjamin Franklin",
    "Waste no more time arguing what a good man should be. Be one." to "Marcus Aurelius",
    "Knowledge is power." to "Francis Bacon",
    "Stay hungry, stay foolish." to "Steve Jobs",
).mapIndexed { i, (t, a) -> Quote(id = i + 1L, text = t, author = a) }
