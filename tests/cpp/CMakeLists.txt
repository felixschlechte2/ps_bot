function(ps_add_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE ps_engine)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

ps_add_test(test_config)
ps_add_test(test_board)
ps_add_test(test_photosynthesis)
