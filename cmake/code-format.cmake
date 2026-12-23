option(FORMAT_CODE "Code formatter" OFF)

if(FORMAT_CODE)
  find_program(FORMATTER clang-format)
  if(FORMATTER)
    # Only moptim's own sources: neither a build directory inside the tree (which holds the fetched
    # googletest) nor the files of a parent project.
    set(SRC_PATTERNS)
    foreach(DIR include src test)
      list(APPEND SRC_PATTERNS ${CMAKE_CURRENT_SOURCE_DIR}/${DIR}/*.cc ${CMAKE_CURRENT_SOURCE_DIR}/${DIR}/*.hh)
    endforeach()
    file(GLOB_RECURSE SRC_FILES ${SRC_PATTERNS})
    add_custom_target(code-format ALL
    ${FORMATTER} -i ${SRC_FILES})
  endif()
endif()
