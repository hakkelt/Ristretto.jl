@testitem "Aqua" tags = [:quality, :multiscale] begin
    using Aqua, MultiscaleTransformOperators
    Aqua.test_all(MultiscaleTransformOperators; persistent_tasks = VERSION >= v"1.11")
end
